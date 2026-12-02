# Experimental INT8 inference

This fork adds opt-in symmetric INT8 weight-only quantization for linear layers
through TorchAO. Activations, VAE and connectors retain their original precision.
The downloaded checkpoint is never modified. This changes outputs and is not a
claim of unchanged task accuracy or guaranteed speedup.

The initial runtime uses PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
Diffusers 0.36.0, Transformers 4.57.6 and TorchAO 0.14.1. TorchAO skips its
incompatible optional C++ extensions on this PyTorch release; the tested INT8
path uses PyTorch operations. Do not infer support for other quantization modes.
TorchAO 0.17.0 is incompatible with this pinned Diffusers import path.

Install the optional dependency into the model environment with
`python -m pip install -e ".[quantization]"`.

```bash
python model/run.py --example robot --quantization int8 \
  --quantize-target both --optimization fast --output work/robot-int8
```

Targets are `transformer` (default), `text_encoder`, or `both`. `none` is the
default quantization mode. Quantization happens on CPU after loading BF16 weights,
before GPU placement. Host RAM must still accommodate the original model.

`inference-config.json` records quantization settings, layer counts, package and
GPU identity, end-to-end generation seconds and peak allocator memory. Timing
excludes checkpoint loading, quantization and initial resident placement. It
includes input preparation, per-request model transfers, sampling, decoding and
video writing. CUDA is synchronized at
measurement boundaries. Allocator reserved memory is not device-wide usage.

## Matched measurements

Prepare and verify assets with the ordinary `--download-only` command first.
Use an otherwise idle GPU. Keep frames, resolution, seed, steps, CFG, source,
reference and prompt identical. Run each configuration in a fresh process:

```bash
python model/tools/benchmark_cuda.py --assets work/model-assets \
  --optimization reference --output work/bench-reference
python model/tools/benchmark_cuda.py --assets work/model-assets \
  --optimization fast --output work/bench-fast \
  --compare work/bench-reference/frames.pt
python model/tools/benchmark_cuda.py --assets work/model-assets \
  --optimization compiled --output work/bench-compiled \
  --compare work/bench-reference/frames.pt
python model/tools/benchmark_cuda.py --assets work/model-assets \
  --optimization fast --quantization int8 --quantize-target both \
  --output work/bench-int8 --compare work/bench-reference/frames.pt
```

Each invocation measures one cold request and two warm requests in one loaded
pipeline; the cold request is excluded from the warm median. It writes videos,
raw final-run pixels and a JSON report. Pixel PSNR/MAE are fidelity diagnostics,
not semantic accuracy: visually inspect highlighting, motion and background.
Repeated exact prompts benefit from the upstream prompt cache in every mode.
Compilation and cold prompt encoding are included in the cold request.

`python model/tools/smoke_quantization.py` tests a small real linear model on CPU
and CUDA, including repeated device transfers. This test does not validate the
full checkpoint or output quality. Full-model acceptance requires the above
measurements and visual review.

Quantization is applied in memory at each process start; this fork does not yet
export a standalone quantized checkpoint. Keep one pipeline loaded to amortize
the CPU quantization cost.
