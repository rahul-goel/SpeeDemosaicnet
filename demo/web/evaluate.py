"""Evaluate the exported Core ML models on this Mac -> results/demo_eval.json (the demo's overview table).

    .venv/bin/python demo/web/evaluate.py                       # every method
    .venv/bin/python demo/web/evaluate.py --only a,b --keep      # only these; keep the others' stored results

PSNR: mean over Kodak24, the 923 clean Gharbi moire test patches and the 53 DIV2K-valid 2040x1356
images, run on the Neural Engine (GPU for the fp32 model). Latency: median of 20 predict() calls on a
1080x1920 frame, per compute unit, after one warm-up call.
"""
import argparse
import json
import os
import statistics

import numpy as np

from methods import METHODS, ROOT
from runtime import UNIT_LABEL, Pool, machine, psnr, rgb_to_raw
from suites import load_rgb, load_suites, moire_clean

N_LAT = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--keep", action="store_true", help="merge into the existing results/demo_eval.json")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results/demo_eval.json")
    only = set(a.only.split(",")) - {""}
    old = json.load(open(out)) if a.keep and os.path.exists(out) else None
    pool = Pool()
    suites = load_suites()
    sets = {"easy": suites["easy"]["files"],
            "hard": moire_clean(),
            "large": suites["large"]["files"]}
    ims = {k: [load_rgb(f) for f in v] for k, v in sets.items()}
    raws = {k: [rgb_to_raw(i) for i in v] for k, v in ims.items()}
    frame = rgb_to_raw(ims["large"][0][:1080, :1920])
    res = {"machine": machine(), "n": {k: len(v) for k, v in sets.items()}, "methods": {}}
    for m in METHODS:
        if only and m["id"] not in only:
            if old and m["id"] in old["methods"]:
                res["methods"][m["id"]] = old["methods"][m["id"]]
            continue
        units = ["gpu", "cpu"] if m["precision"] == "fp32" else ["ane", "gpu", "cpu"]
        r = {"psnr_unit": UNIT_LABEL[units[0]], "psnr": {}, "ms_1080p": {}}
        for k in sets:
            r["psnr"][k] = float(np.mean([psnr(pool.run(m["id"], x, units[0])[0], g)
                                          for x, g in zip(raws[k], ims[k])]))
        for u in units:
            pool.run(m["id"], frame, u)
            r["ms_1080p"][u] = statistics.median(pool.run(m["id"], frame, u, N_LAT)[1])
        pool.models.clear()
        res["methods"][m["id"]] = r
        print(m["id"], json.dumps(r), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
