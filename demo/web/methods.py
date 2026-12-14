"""The demo's methods: one registry shared by the exporter, the evaluator and the server."""
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from dmz.models import GharbiNet  # noqa: E402
from dmz.mosaic import bilinear, malvar, packed_linear_kernel  # noqa: E402
from dmz.zoo import load_run  # noqa: E402

EXPORTS = os.path.join(ROOT, "exports/demo")
PAD = 32  # reflect padding, >= Demosaicnet's receptive radius (31 px); even, so the CFA phase is kept

# (H, W) of every input the demo feeds: Gharbi patches, Kodak (both orientations), webcam 720p,
# video 1080p, DIV2K-valid landscape images. Core ML models have static shapes (the ANE prefers them).
SHAPES = [(128, 128), (512, 768), (768, 512), (720, 1280), (1080, 1920), (1356, 2040)]

TEACHER = dict(params=560_803, macs=142_660)  # GharbiNet: exact parameter count; MACs/px from dmz.models.macs_per_pixel
PRUNED_WIDTHS = [56, 48, 40, 32, 24, 16, 12, 8]


def _m(id, group, label, src, precision="fp16", **kw):
    return dict(id=id, group=group, label=label, src=src, precision=precision, **kw)


METHODS = [
    _m("bilinear", "Classical", "Bilinear", "bilinear", params=0, macs=None),
    _m("malvar", "Classical", "Malvar-He-Cutler", "malvar", params=0, macs=None),
    _m("demosaicnet", "Original", "Demosaicnet (FP32)", "teacher", precision="fp32", **TEACHER),
    _m("student", "Distillation", "Student conv-d6-w24", "weights/student_d6w24.pt"),
    _m("student_ane", "Distillation", "ANE student u64x4", "weights/ane_student_u64x4.pt"),
    _m("demosaicnet_fp16", "Quantization", "Demosaicnet FP16", "teacher", **TEACHER),
    _m("demosaicnet_int8", "Quantization", "Demosaicnet int8", "teacher", precision="int8", **TEACHER),
] + [_m(f"pruned_u{w}", "Pruning", f"Pruned, width {w}/64", f"weights/pruned_u{w}.pt") for w in PRUNED_WIDTHS] + [
    # the techniques stacked: distillation -> channel pruning (75% width, fine-tuned) -> int8
    _m("student_ane_int8", "Combined", "Distilled + int8", "weights/ane_student_u64x4.pt", precision="int8"),
    _m("student_p75", "Combined", "Distilled + pruned 75%", "weights/student_p75.pt"),
    _m("student_p75_int8", "Combined", "Distilled + pruned 75% + int8", "weights/student_p75.pt", precision="int8"),
]

BY_ID = {m["id"]: m for m in METHODS}


class Linear(nn.Module):
    """A linear period-2 demosaicker as one packed 3x3 conv (identical to dmz.mosaic away from borders)."""

    def __init__(self, fn):
        super().__init__()
        self.conv = nn.Conv2d(4, 12, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(packed_linear_kernel(fn))

    def forward(self, raw):
        return F.pixel_shuffle(self.conv(F.pixel_unshuffle(raw, 2)), 2)


class Plain(nn.Module):
    """net(raw) with no optional arguments, so torch.fx can trace it for quantization."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, raw):
        return self.net(raw)


class Padded(nn.Module):
    """raw (1,1,H,W) -> rgb (1,3,H,W) in [0,1]; reflect padding as in the project's evaluation protocol."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, raw):
        y = self.net(F.pad(raw, (PAD,) * 4, mode="reflect"))
        return y[..., PAD:-PAD, PAD:-PAD].clamp(0, 1)


def calib_batches(bs=8):
    """int8 calibration inputs: the Gharbi val patches in data/calib (demo/web/get_data.sh), held out from training
    and not one of the demo's test sets; reflect-padded like every inference input."""
    import glob
    import numpy as np
    from PIL import Image
    from dmz.mosaic import rgb_to_raw
    files = sorted(glob.glob(os.path.join(ROOT, "data/calib/*.png")))
    if not files:
        raise FileNotFoundError("no calibration patches in data/calib: run demo/web/get_data.sh")
    rgb = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]))
    raw = rgb_to_raw(rgb.permute(0, 3, 1, 2).float() / 255)
    return [F.pad(raw[i:i + bs], (PAD,) * 4, mode="reflect") for i in range(0, len(raw), bs)]


def int8(net, calib):
    """W8A8 post-training quantization with coremltools (int8 per-channel affine weights, uint8 affine activations):
    observers calibrated on `calib`, no training. Core ML runs it on the Neural Engine in int8 on M4-class chips."""
    from coremltools.optimize.torch.quantization import (LinearQuantizer, LinearQuantizerConfig,
                                                         ModuleLinearQuantizerConfig)
    cfg = LinearQuantizerConfig(global_config=ModuleLinearQuantizerConfig(
        quantization_scheme="affine", milestones=[0, 0, len(calib), 0]))
    q = LinearQuantizer(Plain(net).eval(), cfg)
    pm = q.prepare(example_inputs=(calib[0][:1],), inplace=False)
    pm.train()
    with torch.no_grad():
        for x in calib + calib[:2]:  # observers freeze at the milestone, so the last two batches only run
            q.step()
            pm(x)
    pm.eval()
    return q.finalize(inplace=False).eval()


def load_net(m):
    """The FP32 PyTorch network of a method (before padding / quantization)."""
    if m["src"] == "bilinear":
        return Linear(bilinear).eval()
    if m["src"] == "malvar":
        return Linear(malvar).eval()
    if m["src"] == "teacher":
        return GharbiNet.from_pretrained().eval()
    net, meta = load_run(os.path.join(ROOT, m["src"]))
    m.setdefault("params", meta.get("params"))
    m.setdefault("macs", meta.get("macs_per_px"))
    return net.eval()


def fill_meta(m):
    """params / MACs per pixel from the run's .meta.json (no weights loaded)."""
    if m["src"].endswith(".pt"):
        meta = json.load(open(os.path.join(ROOT, m["src"].replace(".pt", ".meta.json"))))
        m.setdefault("params", meta.get("params"))
        m.setdefault("macs", meta.get("macs_per_px"))
    return m


for _x in METHODS:
    fill_meta(_x)


def package_path(method_id, shape):
    return os.path.join(EXPORTS, f"{method_id}__{shape[0]}x{shape[1]}.mlpackage")
