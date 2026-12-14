"""results/demo_eval.json (from demo/web/evaluate.py) -> results/RESULTS.md + results/psnr_vs_latency.png.

    python scripts/make_results.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demo/web"))
from methods import METHODS  # noqa: E402

SRC = os.path.join(ROOT, "results/demo_eval.json")
GROUPS = ["Classical", "Original", "Distillation", "Quantization", "Pruning", "Combined"]  # same palette as the demo page
COLORS = {"Classical": "#257de0", "Original": "#f47230", "Distillation": "#00b894", "Quantization": "#f2a600",
          "Pruning": "#ee7fac", "Combined": "#008a17"}
MARKERS = {"Classical": "s", "Original": "D", "Distillation": "o", "Quantization": "^", "Pruning": "v", "Combined": "*"}


def ms(r):
    """Best (lowest) 1080p latency over the compute units it was measured on, and that unit."""
    u = min(r["ms_1080p"], key=r["ms_1080p"].get)
    return r["ms_1080p"][u], u


def table(d):
    n = d["n"]
    head = ("| group | method | params | MACs/px | Kodak24 ({e}) | Gharbi moire ({h}) | DIV2K ({l}) "
            "| 1080p ANE | 1080p GPU | 1080p CPU |").format(e=n["easy"], h=n["hard"], l=n["large"])
    rows = [head, "|" + "---|" * 10]
    for m in METHODS:
        r = d["methods"].get(m["id"])
        if not r:
            continue
        p, t = r["psnr"], r["ms_1080p"]
        f = lambda u: f"{t[u]:.1f} ms" if u in t else "n/a"  # noqa: E731
        rows.append(f"| {m['group']} | {m['label']} | {m.get('params') or 0:,} | "
                    f"{format(m['macs'], ',.0f') if m.get('macs') else '~10'} | "
                    f"{p['easy']:.2f} | {p['hard']:.2f} | {p['large']:.2f} | {f('ane')} | {f('gpu')} | {f('cpu')} |")
    return "\n".join(rows)


def plot(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333",
                         "xtick.color": "#555", "ytick.color": "#555"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    # id -> (short label, offset in points, horizontal alignment); only these points are labelled
    # id -> (short label, offset in points, horizontal alignment); only these points are labelled, the rest are
    # identified by the legend and the table in RESULTS.md
    labels = {"bilinear": ("Bilinear", (6, -3), "left"), "malvar": ("Malvar-He-Cutler", (6, -3), "left"),
              "demosaicnet": ("Demosaicnet FP32", (0, 7), "center"),
              "demosaicnet_fp16": ("FP16", (0, 7), "center"),
              "demosaicnet_int8": ("int8", (7, -3), "left"),
              "student_ane": ("ANE student", (-9, 4), "right"),
              "student_ane_int8": ("Distilled + int8", (-9, -12), "right"),
              "pruned_u8": ("Pruned w8", (6, -3), "left")}
    for ax, (key, title) in zip(axes, [("easy", "Kodak24"), ("hard", "Gharbi moire (hard)")]):
        for g in GROUPS:
            pts = [(m, d["methods"][m["id"]]) for m in METHODS if m["id"] in d["methods"] and m["group"] == g]
            if not pts:
                continue
            xs = [ms(r)[0] for _, r in pts]
            ys = [r["psnr"][key] for _, r in pts]
            if g == "Pruning":
                ax.plot(xs, ys, color=COLORS[g], lw=2, zorder=1)
            ax.scatter(xs, ys, s=110 if g == "Combined" else 42, color=COLORS[g], marker=MARKERS[g], edgecolor="white", linewidth=1.5,
                       zorder=2, label=g)
            for (m, r), x, y in zip(pts, xs, ys):
                if m["id"] in labels:
                    t, off, ha = labels[m["id"]]
                    ax.annotate(f"{t} ({ms(r)[1].upper()})", (x, y), xytext=off, ha=ha,
                                textcoords="offset points", fontsize=7, color="#333")
        ax.set_xscale("log")
        ax.set_xticks([3, 5, 10, 20, 50, 100, 200], ["3", "5", "10", "20", "50", "100", "200"])
        ax.set_xlim(2.5, 300)
        ax.margins(y=0.12)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("1080p latency, ms (log; best compute unit)")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("PSNR (dB, 8 px border excluded)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    mc = d["machine"]
    fig.suptitle(f"PSNR vs. latency on {mc['chip']} ({mc['os']}), Core ML", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    d = json.load(open(SRC))
    mc = d["machine"]
    md = [
        "# Results",
        "",
        f"Measured by `demo/web/evaluate.py` on **{mc['chip']}** ({mc['model']}, {mc['cpu']}, {mc['gpu']}, "
        f"{mc['ram_gb']} GB, {mc['os']}, coremltools {mc['coremltools']}).",
        "",
        "PSNR in dB, 8 px border excluded, computed on the Neural Engine (on the GPU for the FP32 teacher). "
        "int8 = W8A8 post-training quantization (coremltools), calibrated on 500 Gharbi val patches. "
        "Latency is the median of 20 `MLModel.predict()` calls on one 1080x1920 frame, input/output copies "
        "included. The FP32 teacher cannot run on the ANE.",
        "",
        table(d),
        "",
        "![PSNR vs latency](psnr_vs_latency.png)",
        "",
    ]
    open(os.path.join(ROOT, "results/RESULTS.md"), "w").write("\n".join(md))
    plot(d, os.path.join(ROOT, "results/psnr_vs_latency.png"))
    print("wrote results/RESULTS.md, results/psnr_vs_latency.png")


if __name__ == "__main__":
    main()
