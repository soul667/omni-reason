# RTX 5880 inference acceptance — 2026-12-02

Tested on one NVIDIA RTX 5880 Ada 48 GB GPU. All six configurations completed three full video generations each. This is one fixed example, not a task benchmark or a general accuracy claim.

## Protocol

- Upstream commit: `1bd15db51f69e215bd903d4873ffe41cc9b9bf03`; inference changes: `1a478d9`.
- Checkpoint revision: `ad7ecffded453e2d09ede20fa0dc013bcf39ffd4`. All 27 model assets and the robot input were size/SHA-256 verified.
- Official robot example; 25 frames, 448 × 256, 24 fps, 50 steps, CFG 1.5, seed 42.
- Python 3.11.13, PyTorch 2.11.0+cu128, driver 570.211.01, Diffusers 0.36.0, Transformers 4.57.6, TorchAO 0.14.1. This differs from upstream’s Python 3.13/CUDA 13 reference environment.
- One fresh process per configuration, one initial request plus two warm requests in the same loaded pipeline. Exact prompt reuse applies to every warm result.
- Timings synchronize CUDA and include request preparation, per-request transfers, sampling, decoding and MP4 writing. They exclude checkpoint loading, CPU quantization and initial resident placement. Warm values are medians of only two samples.
- Peak memory below is maximum PyTorch allocated memory over the three requests, not total device usage. Tests waited for the selected GPU to become idle; other GPUs on the shared server were in use.

## Results

| Mode | First request (s) | Warm median (s) | Peak allocated (GiB) | PSNR vs reference (dB) |
| --- | ---: | ---: | ---: | ---: |
| reference | 57.60 | 27.32 | 26.17 | reference |
| reuse | 54.10 | 27.52 | 26.27 | exact |
| fast | 48.51 | 22.48 | 26.68 | 52.46 |
| compiled | 58.71 | 20.87 | 26.68 | 46.94 |
| int8 | 45.75 | 26.67 | 14.52 | 45.33 |
| int8-resident | 30.66 | 26.53 | 26.60 | 45.33 |

BF16 compiled was **1.32× faster than default reuse** for warm repeated requests. INT8 offload reduced peak allocated memory by **44.7%**, but was slower than BF16 compiled. INT8 resident showed no clear warm-latency benefit over INT8 offload while using more memory.

INT8 means weight-only linear quantization of both transformer and text encoder; VAE and connectors are unchanged. CPU quantization added 39.74 s at process startup in the offload run. Quantized weights are not exported; keep a pipeline loaded to amortize this cost.

## Quality and limits

Raw final-run pixel comparison uses the full output tensor, normalized from [-1,1] to [0,1]. Default reuse matched reference exactly. Optional modes changed pixels. PSNR is a fidelity diagnostic and does not measure task accuracy.

Visual review sampled frames 0, 12 and 24 for reference, fast, compiled, INT8 offload and INT8 resident. The green robot overlay and main scene/motion were retained in these samples. This does not establish quality on other tasks, resolutions, durations or seeds. Full-video temporal review and a multi-task quality benchmark were not performed.

32 existing/new unit tests passed (16 CLI, 4 quantization control, 5 pipeline, 7 optimization). Real small-model INT8 tests passed CPU/CUDA transfers and the tiny actual transformer’s reference/reuse/fast samplers. All 18 full-model generations completed with finite pixels.

TorchAO 0.14.1 skips optional C++ extensions with this PyTorch version. The tested INT8 path uses PyTorch operators; other quantization configurations are not validated. The runtime reuses a container with unrelated training packages; the model doctor passes, but this is not a claim that every inherited package is mutually compatible.

## Reproduce

See [quantization instructions](quantization.md). Use the benchmark runner with the pinned assets, changing only `--optimization`, `--quantization`, `--quantize-target` and `--resident`. Original measurements are stored in [benchmarks/rtx5880-20261202](benchmarks/rtx5880-20261202).
