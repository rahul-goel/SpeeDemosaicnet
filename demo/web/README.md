# Live demo: Demosaicnet, distilled, pruned and quantized, on a MacBook

A local web page (layout after the [Demosaicnet project page](https://groups.csail.mit.edu/graphics/demosaicnet/))
that demosaicks images and video frames on the fly with Core ML, on the Neural Engine, GPU or CPU, and reports
PSNR, latency/FPS and the hardware the model ran on.

`./run.sh` at the repo root does all of this. By hand:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
demo/web/get_data.sh [--video]                # Kodak24, Gharbi moire test, DIV2K valid (+ Park Joy) -> data/
.venv/bin/python demo/web/export.py           # 18 methods x 6 shapes -> exports/demo/*.mlpackage (~7 min)
.venv/bin/python demo/web/evaluate.py         # overview table -> results/demo_eval.json (optional)
.venv/bin/python demo/web/server.py           # http://127.0.0.1:8000
```

## Methods (`methods.py`)

| group | method | source |
|---|---|---|
| Classical | Bilinear, Malvar-He-Cutler | `dmz.mosaic`, as one packed 3x3 conv (`packed_linear_kernel`) |
| Original | Demosaicnet (FP32) | Gharbi et al. pretrained weights (`GharbiNet.from_pretrained`); GPU/CPU only (the ANE has no fp32) |
| Distillation | Student conv-d6-w24 | `weights/student_d6w24.pt` |
| Distillation | ANE student u64x4 | `weights/ane_student_u64x4.pt` |
| Quantization | Demosaicnet FP16 | teacher, Core ML fp16 |
| Pruning | widths 56 ... 8 (of 64) | `weights/pruned_u*.pt` (uniform channel pruning + fine-tune) |

Students and pruned models run in fp16. Every model gets the evaluation protocol's 32 px reflect padding
inside the Core ML graph, and all ops (pad and clamp included) run on the selected unit: the page prints
Core ML's compute plan for every result.

## What is measured

- **Input**: the RGB image or frame is re-mosaicked to GRBG Bayer. The MacBook camera only delivers processed
  frames, so the webcam path re-mosaicks too.
- **Latency**: wall time of one `MLModel.predict()` call from Python, input/output copies included (about 5 ms of
  a 1080p call is this copy: bilinear's floor). Images: median of 5 calls after one warm-up. Calls are serialised,
  so two requests never share an accelerator.
- **Model FPS** (video) = 1000 / median model latency over the last 30 frames. **End-to-end FPS** also counts
  decode, mosaicking, PSNR, JPEG encoding and the transfer to the browser. The client keeps two frames in flight,
  so frame k's PSNR + JPEG overlap frame k+1's inference (student, 1080p, ANE: 27 -> 34 fps end to end); that
  CPU contention adds ~2-3 ms to the live model latency. `evaluate.py` times each model alone.
- **PSNR** against the original, 8 px border excluded.

Core ML models have static shapes: 128x128 (Gharbi patches), 512x768 and 768x512 (Kodak), 720x1280 (webcam),
1080x1920 (video), 1356x2040 (DIV2K). Webcam frames are center-cropped/resized to 720p (1080p if the camera
gives it).
