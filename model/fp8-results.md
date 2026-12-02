# RTX 5880 FP8 inference qualification

These runs use the standalone Omni-Reason pipeline, not the vLLM-Omni port.
The GPU is RTX 5880 Ada (48 GB), with PyTorch 2.11.0+cu128 and TorchAO
0.14.1. Dynamic FP8 quantizes transformer weights and activations only.
Each run retains 50 steps, 25 frames, 448×256, CFG 1.5, and seed 42.
Warm medians contain two requests after the first request.

| Workload | BF16 compiled (s) | FP8 compiled (s) | Speedup | Pixel PSNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Robot highlighting | 20.87 | 12.89 | 1.62× | 29.00 vs reference BF16 |
| Reference-guided colorization | 20.78 | 13.16 | 1.58× | 34.75 vs compiled BF16 |

FP8 warm peak allocated memory is about 14.5 GiB. Cold requests include
first-shape compilation and are substantially slower; CPU quantization is
also performed at process startup and timed separately. FP8 changes pixels;
these two sample-level checks do not establish task accuracy or lossless
quantization. Use the default BF16 mode when exact results are required.

Block attention is an experimental same-mask path: the robot example's warm
median is 20.51 s. Short 25-step and 12-step measurements (16.85 s and 5.46 s)
are different sampling settings and not same-workload speedups.

Raw reports are under `benchmarks/rtx5880-20261202-round2/`.

## Selective FP8 (2026-12-03)

`--quantization fp8-ffn` quantizes only transformer feed-forward linear
layers. On the same 50-step robot example, warm median latency was 18.43 s,
peak warm allocated memory 20.68 GiB, and PSNR against BF16 reference was
34.35 dB (versus 29.00 dB for full-transformer FP8). The tested default FP8
remains faster. The first selective-FP8 request took 145.25 s including
compilation; its two warm measurements were 16.59 and 20.27 s.

An experimental per-row FP8 configuration succeeded on a small linear layer
but produced non-finite pixels on the full model; it is not offered as a
supported mode. The two completed FP8 modes remain approximate.
