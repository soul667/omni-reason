"""Matched CUDA timing/quality probe; run from repository root after asset download."""
import json
from pathlib import Path
import statistics
import time

import torch
from omni_reason import OmniReasonPipeline
from omni_reason.cli import inputs, parser, window_options
from omni_reason.quantization import apply_quantization


def main():
    p = parser()
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--compare', type=Path, help='Raw frames.pt from matched baseline')
    args = p.parse_args()
    if args.backend != 'cuda' or args.repeats < 2:
        p.error('Requires CUDA and at least two repeats (cold + warm)')
    if args.output.exists():
        p.error('Output already exists')
    if args.compare:
        baseline = json.loads((args.compare.parent / 'benchmark.json').read_text())['arguments']
        for key in ('example', 'source', 'prompt', 'ref', 'frames', 'bucket', 'steps',
                    'cfg_scale', 'seed', 'source_frames', 'reference_frames',
                    'source_start', 'reference_start'):
            if baseline.get(key) != getattr(args, key):
                p.error(f'Baseline workload differs: {key}')
    prompt, _, sources, refs = inputs(args)
    def resolve(paths):
        return [str(Path(x) if Path(x).is_absolute() else args.assets / x) for x in paths]
    sources, refs = resolve(sources), resolve(refs)
    args.output.mkdir(parents=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    pipe = OmniReasonPipeline.from_pretrained(args.assets, torch_dtype=torch.bfloat16,
                                             local_files_only=True)
    loaded = time.perf_counter()
    quantization = apply_quantization(pipe, args.quantization, args.quantize_target)
    quantized = time.perf_counter()
    pipe.to('cuda') if args.resident else pipe.enable_model_cpu_offload()
    report = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'prompt': prompt, 'sources': sources, 'references': refs,
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(), 'quantization': quantization,
              'load_seconds': loaded-started, 'quantization_seconds': quantized-loaded,
              'runs': []}
    for index in range(args.repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = pipe(prompt, sources, refs, num_frames=args.frames,
                      height=args.bucket[0], width=args.bucket[1],
                      num_inference_steps=args.steps, guidance_scale=args.cfg_scale,
                      seed=args.seed, optimization=args.optimization,
                      output_dir=args.output / f'run-{index}', **window_options(args))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        report['runs'].append({'seconds': seconds,
                              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                              'peak_reserved_bytes': torch.cuda.max_memory_reserved()})
        frames = result.frames.detach().float().cpu()
        if not torch.isfinite(frames).all():
            raise RuntimeError('Non-finite generated pixels')
        del result
        print(json.dumps(report['runs'][-1]), flush=True)
        (args.output / 'benchmark.json').write_text(json.dumps(report, indent=2)+'\n')
    report['warm_median_seconds'] = statistics.median(x['seconds'] for x in report['runs'][1:])
    torch.save(frames, args.output / 'frames.pt')
    if args.compare:
        reference = torch.load(args.compare, map_location='cpu', weights_only=True).float()
        if reference.shape != frames.shape:
            raise ValueError('Baseline frame shape differs')
        # Pixels are [-1,1]. Normalize to [0,1] for PSNR and MAE.
        difference = (frames-reference)/2
        mse = difference.square().mean().item()
        report['comparison'] = {'baseline': str(args.compare), 'mse': mse,
                                'mae': difference.abs().mean().item(),
                                'psnr_db': -10*__import__('math').log10(mse) if mse else None,
                                'exact': torch.equal(reference, frames),
                                'note': 'Pixel fidelity, not semantic task accuracy'}
    (args.output / 'benchmark.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
