"""Every released weight file loads strictly, has its recorded size, and demosaicks a Kodak image well.

    python tests/test_weights.py        (or: python -m pytest tests/)
"""
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dmz.evaluate import padded_apply, psnr  # noqa: E402
from dmz.models import n_params  # noqa: E402
from dmz.mosaic import rgb_to_raw  # noqa: E402
from dmz.zoo import load_run  # noqa: E402

KODIM05_ANE_STUDENT = 39.966  # dB, recorded when the weights were released


def kodim05():
    img = np.asarray(Image.open(os.path.join(ROOT, "demo/samples/kodak_kodim05.png")).convert("RGB"))
    return torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float() / 255


def test_weights():
    gt = kodim05()
    raw = rgb_to_raw(gt)
    res = {}
    for pt in sorted(glob.glob(os.path.join(ROOT, "weights/*.pt"))):
        net, meta = load_run(pt)  # load_state_dict is strict: every key and shape must match
        assert n_params(net) == meta["params"], (pt, n_params(net), meta["params"])
        with torch.no_grad():
            out = padded_apply(net, raw).clamp(0, 1)
        assert out.shape == gt.shape
        res[meta["name"]] = p = float(psnr(out, gt))
        assert p > 35, (pt, p)  # Malvar-He-Cutler gets ~34 dB on kodim05
    assert len(res) == 11, res
    assert abs(res["ane_student_u64x4"] - KODIM05_ANE_STUDENT) < 0.01, res["ane_student_u64x4"]
    return res


if __name__ == "__main__":
    for k, v in test_weights().items():
        print(f"ok  {k:20s} kodim05 {v:.2f} dB")
