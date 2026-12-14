"""Export every demo method to static-shape Core ML packages in exports/demo/.

    .venv/bin/python demo/web/export.py                 # all methods x all shapes (skips existing)
    .venv/bin/python demo/web/export.py --only student --shapes 1080x1920

fp32 / fp16: ML Program with that compute precision (the Neural Engine only runs fp16, so the fp32
model executes on GPU/CPU). int8: W8A8 post-training quantization (methods.int8), then the same fp16 conversion.
"""
import argparse
import os
import warnings

import torch

from methods import BY_ID, EXPORTS, METHODS, SHAPES, Padded, calib_batches, int8, load_net, package_path

warnings.filterwarnings("ignore")


def convert(model, shape, path, fp16):
    import coremltools as ct
    x = torch.rand(1, 1, *shape)
    with torch.no_grad():
        tr = torch.jit.trace(model, x)
    ml = ct.convert(tr, inputs=[ct.TensorType(name="raw", shape=x.shape)], outputs=[ct.TensorType(name="rgb")],
                    convert_to="mlprogram",
                    compute_precision=ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32,
                    minimum_deployment_target=ct.target.macOS15)
    ml.short_description = os.path.basename(path)
    ml.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(m["id"] for m in METHODS))
    ap.add_argument("--shapes", default=",".join(f"{h}x{w}" for h, w in SHAPES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(EXPORTS, exist_ok=True)
    shapes = [tuple(map(int, s.split("x"))) for s in a.shapes.split(",")]
    for mid in a.only.split(","):
        m = BY_ID[mid]
        todo = [s for s in shapes if a.force or not os.path.exists(package_path(mid, s))]
        if not todo:
            continue
        net = load_net(m)
        if m["precision"] == "int8":
            net = int8(net, calib_batches())
        model = Padded(net).eval()
        for s in todo:
            convert(model, s, package_path(mid, s), fp16=m["precision"] != "fp32")
            print("saved", package_path(mid, s), flush=True)


if __name__ == "__main__":
    main()
