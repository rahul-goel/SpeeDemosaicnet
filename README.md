# SpeeDemosaicnet

*Demosaicnet on a MacBook: distilled, pruned and quantized*

**6.5940 EfficientML.ai, Fall 2026 course project** · Rahul Goel, Nnamdi Obi, Arvind Seshan

Gharbi et al.'s *Deep Joint Demosaicking and Denoising* (SIGGRAPH Asia 2016, "Demosaicnet") turns a camera's
Bayer raw into an RGB image very well, but at 142k multiply-accumulates per pixel. That is about 200 ms for a 1080p
frame on an M4 MacBook's GPU. We make it fit a real-time budget on the Apple Neural Engine (ANE) with three of the
course's techniques, separately and stacked: **knowledge distillation** into small students, **structured channel
pruning**, and **FP16 / int8 quantization** for the ANE. This repository releases the trained weights (6 MB in total), the inference and
evaluation code, and the live demo. Everything runs on a MacBook with one command.

**Demo video:** https://youtu.be/nhZJsACXxIg

## Run it (one command)

Needs macOS 14+ on Apple silicon, about 2 GB of disk space, and Python 3.10-3.13. `run.sh` finds a suitable Python
itself; with [uv](https://docs.astral.sh/uv/) installed (`brew install uv`) it fetches one.

```bash
git clone https://github.com/rahul-goel/SpeeDemosaicnet.git && cd SpeeDemosaicnet
./run.sh
```

`run.sh` runs these steps, and each one skips work that is already done. Measured from a fresh clone on an M4
MacBook Pro: **13 minutes** to the results (plus download time on a slower connection):

| step | what | output | first run |
|---|---|---|---|
| 1 | Python venv + dependencies (~1 GB download) | `.venv/` | 1-5 min |
| 2 | check every released weight file in PyTorch (strict load, size, PSNR on a Kodak image) | | 10 s |
| 3 | download the test data (Kodak24, Gharbi moire test, DIV2K validation) and 500 int8 calibration patches (Gharbi val) | `data/` | 2 min |
| 4 | export all 18 methods to static-shape Core ML packages | `exports/demo/` | 7 min |
| 5 | PSNR on all three test sets + 1080p latency on ANE / GPU / CPU | `results/demo_eval.json` | 4 min |
| 6 | table and figure | `results/RESULTS.md`, `results/psnr_vs_latency.png` | |
| | the live demo | http://127.0.0.1:8000 | |

Options: `./run.sh --no-demo` stops after the results. `./run.sh --demo` only starts the demo.
`./run.sh --video` also fetches the 1.5 GB test video for the demo's video tab, which needs `brew install ffmpeg`.
The webcam tab needs no data.

The repository ships our own numbers from an M4 MacBook Pro in `results/`, so you can compare your run with them.

## Results (Apple M4, Core ML)

PSNR in dB, 8 px border excluded. "Hard" = the 923 Gharbi moire test patches that do not overlap our training
data. Latency: one 1080x1920 frame, median of 20 `predict()` calls, input/output copies included (~5 ms of it).
int8 = W8A8 post-training quantization (coremltools: int8 per-channel weights, uint8 activations), calibrated on 500
Gharbi validation patches, no training; the M4 Neural Engine computes it in int8.

| method | params | MACs/px | Kodak24 | Gharbi moire (hard) | DIV2K | 1080p, ANE | 1080p, GPU |
|---|---|---|---|---|---|---|---|
| Bilinear | 0 | ~10 | 30.21 | 27.36 | 31.98 | 8.3 ms | 7.0 ms |
| Malvar-He-Cutler | 0 | ~10 | 35.84 | 30.49 | 36.74 | 8.4 ms | 6.2 ms |
| Demosaicnet, FP32 (original) | 561k | 142,660 | 42.17 | 36.64 | 42.39 | n/a | 196.1 ms |
| **Quantization:** Demosaicnet, FP16 | 561k | 142,660 | 42.17 | 36.64 | 42.39 | 55.3 ms | 171.2 ms |
| **Pruning:** width 32 of 64 | 142k | 36,772 | 41.63 | 35.17 | 41.67 | 26.9 ms | 57.0 ms |
| **Pruning:** width 16 of 64 | 37k | 9,748 | 40.85 | 33.85 | 40.64 | 18.4 ms | 22.9 ms |
| **Distillation:** student conv-d6-w24 | 30k | 7,452 | 41.23 | 33.86 | 41.16 | 13.6 ms | 17.9 ms |
| **Distillation:** ANE student u64x4 | 180k | 14,844 | 41.79 | 35.21 | 41.64 | 15.5 ms | 27.3 ms |
| **Quantization:** Demosaicnet, int8 | 561k | 142,660 | 40.55 | 35.91 | 40.67 | 36.9 ms | 180.3 ms |
| **Combined:** distilled + int8 | 180k | 14,844 | 40.85 | 34.88 | 40.67 | 13.8 ms | 27.6 ms |
| **Combined:** distilled + pruned 75% | 102k | 8,559 | 41.46 | 34.90 | 41.29 | 13.6 ms | 24.3 ms |
| **Combined:** distilled + pruned 75% + int8 | 102k | 8,559 | 40.46 | 34.41 | 40.31 | 13.0 ms | 25.2 ms |

All 18 methods (every pruning width, CPU latency): [`results/RESULTS.md`](results/RESULTS.md).

![PSNR vs. latency](results/psnr_vs_latency.png)

What we learned:

1. **FP16 is free**: the teacher in FP16 loses no PSNR, and it moves from the GPU (196 ms) to the ANE (55 ms).
2. **Distillation wins the trade-off.** The ANE student keeps Kodak24 within 0.4 dB of Demosaicnet at 1/10 the
   MACs and runs a 1080p frame in 15.5 ms (~65 fps model time) on the ANE. The 30k-parameter student is 19x cheaper
   in MACs and within 1 dB.
3. **Pruning degrades gracefully, but deep-narrow nets are slow for their MACs**: pruned width 16 has 1.3x the
   small student's MACs but is 35% slower on the ANE, because its 15 layers are each memory-bound.
4. **Hard cases need capacity.** On moire patches the gap to the teacher is 1.4 dB for the ANE student and
   2.8 dB for the small student. The ANE student's quarter-resolution branch adds that capacity for only ~2 ms on
   the ANE.
5. **int8 speeds big models, and costs most on easy images.** It makes the teacher 1.5x faster on the ANE
   (55 -> 37 ms) but the students only 5-11%. Its PSNR cost is small on the hard moire patches (-0.3 dB for the
   student) and larger on clean photographs (-0.9 dB on Kodak24): the 8-bit activations add a roughly constant
   error that matters most where the model is otherwise very accurate.
6. **Stacking.** Distillation gives almost all of the speed-up (55 -> 15.5 ms). Pruning and int8 on top of the
   student save another 1.7-2.5 ms per frame for 0.3-1.3 dB on Kodak24 (all three stacked: 13.0 ms, -1.3 dB).
   For quality per millisecond, the plain distilled student in FP16 is our pick.

## The released models (`weights/`)

Each model is a PyTorch state dict (`.pt`) plus its architecture spec (`.meta.json`). The teacher is Gharbi et al.'s
original pretrained model, which ships in the [`demosaicnet`](https://pypi.org/project/demosaicnet/) pip package.

| file | what | architecture |
|---|---|---|
| `ane_student_u64x4` | distilled student for the ANE (recommended) | raw -> pixel_unshuffle -> 3x3 stem 4->24; quarter-res branch (1x1 96->64, 4 x 3x3 64->64, 1x1 64->96) added back; 3 x 3x3 24->24; 3x3 head ->12 + linear 3x3 skip; pixel_shuffle. LeakyReLU(0.1) |
| `student_d6w24` | small distilled student | same without the quarter-res branch, 6 layers of width 24 |
| `pruned_u{56..8}` | Demosaicnet with every layer uniformly channel-pruned to width w of 64, then fine-tuned | Demosaicnet's graph, raw input, folded linear ops |
| `student_p75` | the ANE student channel-pruned to 75% width (body 24->18, branch 64->48), then fine-tuned with the teacher | as `ane_student_u64x4` with those widths |

int8 models are not separate files: `demo/web/export.py` quantizes these weights when it exports them.

```python
import torch
from dmz.zoo import load_run
from dmz.mosaic import rgb_to_raw
from dmz.evaluate import padded_apply

net, meta = load_run("weights/ane_student_u64x4.pt")
raw = rgb_to_raw(rgb)                      # rgb: (B,3,H,W) in [0,1] -> GRBG Bayer raw (B,1,H,W); H, W divisible by 4
with torch.no_grad():
    out = padded_apply(net, raw).clamp(0, 1)   # 32 px reflect padding, as in all our numbers
```

`python tests/test_weights.py` checks every file. That check also runs on Linux and Windows. Only Core ML and the
demo need a Mac.

**Not included:** the training code, data pipeline and hyper-parameters. The networks are small enough that
the weights alone reproduce every number above.

## The live demo

`./run.sh --demo` serves a local page that demosaicks test images, video or your webcam with any of the 18 methods
on the ANE, GPU or CPU. It shows the output, the error map, PSNR, latency or fps, and where Core ML placed each op.
[`demo/web/README.md`](demo/web/README.md) describes the measurements.

## Layout

```
run.sh                  the one button
weights/                released models (.pt + .meta.json)
dmz/                    models.py (architectures), mosaic.py (Bayer + bilinear/Malvar), evaluate.py, zoo.py (loader)
demo/web/               methods.py (the 18 methods), export.py (-> Core ML), evaluate.py (PSNR + latency),
                        server.py + static/ (the demo page), get_data.sh (test data)
scripts/make_results.py results/demo_eval.json -> results/RESULTS.md + figure
tests/test_weights.py   release check
results/                our numbers on an M4 MacBook Pro
```

## Evaluation protocol

The test RGB image is re-mosaicked to Gharbi's GRBG pattern. The raw is reflect-padded by 32 px (more than
Demosaicnet's 31 px receptive radius) and the output is clamped to [0, 1]. PSNR is computed over RGB, excludes an
8 px border, and is averaged per image. Noise-free, sRGB 8-bit.

## Credits

- Demosaicnet: M. Gharbi, G. Chaurasia, S. Paris, F. Durand, *Deep Joint Demosaicking and Denoising*, ACM TOG
  (SIGGRAPH Asia) 2016. Pretrained weights and the moire test set:
  [groups.csail.mit.edu/graphics/demosaicnet](https://groups.csail.mit.edu/graphics/demosaicnet/).
- Kodak Lossless True Color Image Suite; DIV2K (Agustsson & Timofte, CVPR-W 2017); Park Joy (SVT, via Xiph.org).
  Datasets are downloaded from their sources and not redistributed, except 4 Kodak images in `demo/samples/`.
- Our students were trained partly on DIV2K, which is licensed for academic research only, so the released weights
  are for research and educational use.
- Code and weights: MIT license ([`LICENSE`](LICENSE)). The pruned models derive from Gharbi et al.'s pretrained
  Demosaicnet (MIT, Copyright (c) 2016 Michael Gharbi); its notice is reproduced in `LICENSE`.
