# Results

Measured by `demo/web/evaluate.py` on **Apple M4** (Mac16,12, 4P + 6E cores, 10-core GPU, 32 GB, macOS 15.7.4, coremltools 9.0).

PSNR in dB, 8 px border excluded, computed on the Neural Engine (on the GPU for the FP32 teacher). int8 = W8A8 post-training quantization (coremltools), calibrated on 500 Gharbi val patches. Latency is the median of 20 `MLModel.predict()` calls on one 1080x1920 frame, input/output copies included. The FP32 teacher cannot run on the ANE.

| group | method | params | MACs/px | Kodak24 (24) | Gharbi moire (923) | DIV2K (53) | 1080p ANE | 1080p GPU | 1080p CPU |
|---|---|---|---|---|---|---|---|---|---|
| Classical | Bilinear | 0 | ~10 | 30.21 | 27.36 | 31.98 | 8.3 ms | 7.0 ms | 7.4 ms |
| Classical | Malvar-He-Cutler | 0 | ~10 | 35.84 | 30.49 | 36.74 | 8.4 ms | 6.2 ms | 7.5 ms |
| Original | Demosaicnet (FP32) | 560,803 | 142,660 | 42.17 | 36.64 | 42.39 | n/a | 196.1 ms | 572.8 ms |
| Distillation | Student conv-d6-w24 | 29,964 | 7,452 | 41.23 | 33.86 | 41.16 | 13.6 ms | 17.9 ms | 29.3 ms |
| Distillation | ANE student u64x4 | 179,708 | 14,844 | 41.79 | 35.21 | 41.64 | 15.5 ms | 27.3 ms | 44.1 ms |
| Quantization | Demosaicnet FP16 | 560,803 | 142,660 | 42.17 | 36.64 | 42.39 | 55.3 ms | 171.2 ms | 266.8 ms |
| Quantization | Demosaicnet int8 | 560,803 | 142,660 | 40.55 | 35.91 | 40.67 | 36.9 ms | 180.3 ms | 1120.7 ms |
| Pruning | Pruned, width 56/64 | 430,227 | 109,708 | 42.15 | 36.48 | 42.35 | 46.1 ms | 156.4 ms | 235.2 ms |
| Pruning | Pruned, width 48/64 | 316,931 | 81,076 | 41.99 | 36.12 | 42.19 | 37.5 ms | 126.5 ms | 193.6 ms |
| Pruning | Pruned, width 40/64 | 220,915 | 56,764 | 41.85 | 35.71 | 41.98 | 31.1 ms | 108.9 ms | 160.6 ms |
| Pruning | Pruned, width 32/64 | 142,179 | 36,772 | 41.63 | 35.17 | 41.67 | 26.9 ms | 57.0 ms | 90.2 ms |
| Pruning | Pruned, width 24/64 | 80,723 | 21,100 | 41.34 | 34.62 | 41.29 | 22.2 ms | 46.3 ms | 76.2 ms |
| Pruning | Pruned, width 16/64 | 36,547 | 9,748 | 40.85 | 33.85 | 40.64 | 18.4 ms | 22.9 ms | 52.1 ms |
| Pruning | Pruned, width 12/64 | 20,939 | 5,692 | 39.87 | 33.05 | 39.68 | 16.4 ms | 22.8 ms | 38.5 ms |
| Pruning | Pruned, width 8/64 | 9,651 | 2,716 | 38.55 | 32.39 | 38.70 | 13.7 ms | 20.1 ms | 27.3 ms |
| Combined | Distilled + int8 | 179,708 | 14,844 | 40.85 | 34.88 | 40.67 | 13.8 ms | 27.6 ms | 313.5 ms |
| Combined | Distilled + pruned 75% | 102,024 | 8,559 | 41.46 | 34.90 | 41.29 | 13.6 ms | 24.3 ms | 36.0 ms |
| Combined | Distilled + pruned 75% + int8 | 102,024 | 8,559 | 40.46 | 34.41 | 40.31 | 13.0 ms | 25.2 ms | 247.2 ms |

![PSNR vs latency](psnr_vs_latency.png)
