"""Prepare the component model and generate a video answer."""
import argparse
import json
from pathlib import Path
import sys

from . import assets, settings


def parser(prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument('--backend', choices=['cuda', 'trainium'], default='cuda', help='Execution backend; default: cuda. See model/README.md for environment setup.')
    neuron = p.add_argument_group('Trainium options (separate Neuron environment)')
    cuda = p.add_argument_group('CUDA options')
    neuron.add_argument('--chip-ids', default='0', help='Explicit Trainium2 chip IDs, e.g. 0 or 0,1')
    neuron.add_argument('--advanced-cp', action='store_true', help='Enable the documented 4/8/16-chip context-parallel configurations')
    neuron.add_argument('--decode-threads', type=int, default=6, help='Trainium CPU VAE decoder threads')
    neuron.add_argument('--cache-dir', type=Path, default=Path('work/neuron-cache'), help='Persistent Trainium compilation/verification-cache directory')
    choice = p.add_mutually_exclusive_group()
    choice.add_argument('--example', choices=['robot', 'colorization'], help='Included example; default: robot')
    choice.add_argument('--source', action='append', help='Input video; repeat for multiple inputs')
    prompt = p.add_mutually_exclusive_group()
    prompt.add_argument('--prompt', help='Task instruction for your own input')
    prompt.add_argument('--prompt-file', type=Path, help='UTF-8 instruction file')
    p.add_argument('--ref', action='append', help='Optional reference image/video; repeat as needed')
    p.add_argument('--assets', type=Path, default=Path('work/model-assets'))
    p.add_argument('--checkpoint', type=Path, help='Local component model exported by training/run.py')
    p.add_argument('--output', type=Path, default=Path('work/robot-output'))
    p.add_argument('--offline', action='store_true', help='Require verified local assets; no downloads')
    p.add_argument('--download-only', action='store_true', help='Prepare assets without loading an accelerator')
    p.add_argument('--dry-run', action='store_true', help='Show the plan without downloading or generating')
    p.add_argument('--doctor', action='store_true', help='Check the selected backend; no downloads or generation')
    p.add_argument('--frames', type=int, default=settings.FRAMES)
    p.add_argument('--source-frames', type=int, help='Input window frames (8n+1); defaults to --frames')
    p.add_argument('--reference-frames', type=int, help='Video reference frames (8n+1); images retain one frame')
    p.add_argument('--source-start', type=int, default=0, help='Input start index on the 24-fps timeline')
    p.add_argument('--reference-start', type=int, default=0, help='Video reference start index on the 24-fps timeline')
    p.add_argument('--bucket', type=int, nargs=2, default=[settings.HEIGHT, settings.WIDTH], metavar=('H', 'W'))
    p.add_argument('--steps', type=int, default=settings.STEPS)
    p.add_argument('--cfg-scale', type=float, default=settings.GUIDANCE_SCALE)
    p.add_argument('--seed', type=int, default=settings.SEED)
    cuda.add_argument('--resident', action='store_true', help='Keep inference models on the GPU; requires more memory')
    cuda.add_argument('--optimization', choices=settings.OPTIMIZATIONS, default=settings.OPTIMIZATION,
                   help='reuse preserves reference outputs; fast/compiled may change floating-point rounding')
    cuda.add_argument('--quantization', choices=['none', 'int8', 'fp8', 'fp8-ffn'], default='none',
                   help='Experimental torchao INT8 weights or FP8 weights/activations; changes outputs')
    cuda.add_argument('--quantize-target', choices=['transformer', 'text_encoder', 'both'],
                   default='transformer')
    return p


def inputs(args):
    if args.source:
        prompt = args.prompt_file.read_text(encoding='utf-8') if args.prompt_file else args.prompt
        if not prompt or not prompt.strip():
            raise ValueError('--source requires a nonempty --prompt or --prompt-file')
        for path in args.source + (args.ref or []):
            if not Path(path).is_file():
                raise ValueError(f'Input file not found: {path}')
        return prompt.strip(), [], args.source, args.ref or []
    if args.prompt is not None or args.prompt_file or args.ref:
        raise ValueError('Use --source with your own instruction or references; fixed examples bind all inputs.')
    example = assets.resource('examples.json')[args.example or 'robot']
    return (example['prompt'], example['files'],
            [f['path'] for f in example['files'] if f['role'] == 'input'],
            [f['path'] for f in example['files'] if f['role'] == 'reference'])


def generate(args, paths, prompt, sources, references):
    if args.backend == 'trainium':
        from .neuron.interface import generate as generate_trainium
        return generate_trainium(args, paths, prompt, sources, references)
    import torch
    from .pipeline import OmniReasonPipeline
    location = paths['model_index.json'].parent
    pipe = OmniReasonPipeline.from_pretrained(location, torch_dtype=torch.bfloat16,
                                             local_files_only=True)
    from .quantization import apply_quantization
    quantization = apply_quantization(pipe, args.quantization, args.quantize_target)
    if args.resident:
        pipe.to('cuda')
    else:
        pipe.enable_model_cpu_offload()
    def resolve(names):
        return [str(paths[name] if name in paths else Path(name).resolve()) for name in names]
    sources, references = resolve(sources), resolve(references)
    import time
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = pipe(prompt, sources, references, num_frames=args.frames,
                  height=args.bucket[0], width=args.bucket[1], num_inference_steps=args.steps,
                  guidance_scale=args.cfg_scale, seed=args.seed, output_dir=args.output.resolve(),
                  optimization=args.optimization, **window_options(args))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    config = {'model_format': 'components', 'assets': str(location.resolve()),
              'prompt': prompt, 'sources': sources, 'references': references,
              'frames': args.frames, 'height': args.bucket[0], 'width': args.bucket[1],
              'steps': args.steps, 'cfg_scale': args.cfg_scale, 'seed': args.seed,
              'fps': pipe.config.fps, 'dtype': 'bfloat16', 'sampling_state_dtype': 'float32',
              'model_cpu_offload': not args.resident,'optimization':args.optimization}
    config.update(quantization=quantization, generation_seconds=elapsed,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  gpu_name=torch.cuda.get_device_name())
    config.update(window_options(args))
    if args.checkpoint:
        import hashlib
        config['training_export_sha256'] = hashlib.sha256((location / 'export.json').read_bytes()).hexdigest()
    config_path = args.output / 'inference-config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    return result.paths, config_path


def window_options(args):
    return {name: getattr(args, name) for name in
            ('source_frames', 'reference_frames', 'source_start', 'reference_start')
            if getattr(args, name, None) is not None}


def main(argv=None, prog=None):
    args = parser(prog).parse_args(argv)
    try:
        if args.backend != 'cuda' and args.quantization != 'none':
            raise ValueError('Quantization is supported only for the CUDA backend')
        if args.doctor:
            if args.backend == 'trainium':
                from .neuron.interface import doctor
                report = doctor(args)
            else:
                from .diagnostics import doctor
                report = doctor()
            print(json.dumps(report, indent=2))
            return 0 if report['status'] == 'PASS' else 2
        if args.backend == 'trainium':
            from .neuron.interface import validate
            validate(args)
        prompt, examples, sources, references = inputs(args)
        settings.validate(args.frames, *args.bucket, args.steps, args.cfg_scale)
        from .media_plan import check_capacity
        check_capacity(args.frames, *args.bucket, sources, references, **window_options(args))
        rows = [] if args.checkpoint else assets.model_files()
        release = assets.resource('weights.json')
        if args.checkpoint:
            print(f'Model: local training export {args.checkpoint.resolve()}', flush=True)
            print('The export supplies model components; published weights are not substituted.', flush=True)
        else:
            print(f'Model: {release["hf_repository"]}; pinned revision: {release["hf_runtime_commit"]}', flush=True)
        if rows or examples:
            size = sum(x['bytes'] for x in rows + examples)
            size = f'{size / 1e9:.2f} GB' if size >= 1e9 else f'{size / 1e6:.1f} MB'
            print(f'Required assets: {size}; verified files are reused.', flush=True)
        if args.dry_run:
            print(json.dumps({'backend':args.backend,'chip_ids':args.chip_ids if args.backend=='trainium' else None,
                              'input': sources, 'reference': references, 'prompt': prompt,
                              'frames': args.frames, 'bucket': args.bucket, 'steps': args.steps,
                              'cfg_scale': args.cfg_scale, 'seed': args.seed,'optimization':args.optimization,
                              'quantization': args.quantization, 'quantize_target': args.quantize_target,
                              'assets': str(args.assets), 'checkpoint': str(args.checkpoint) if args.checkpoint else None,
                              'output': str(args.output), **window_options(args)}, indent=2))
            return 0
        if not args.download_only and args.output.exists():
            raise ValueError('Output already exists; choose a new --output directory.')
        if not args.download_only and args.backend == 'cuda':
            import torch
            if not torch.cuda.is_available():
                raise ValueError('A CUDA GPU is required; use --download-only to prepare on a CPU host.')
        elif not args.download_only:
            from .neuron.interface import doctor
            if doctor(args)['status'] != 'PASS':
                raise ValueError('Trainium runtime is unavailable; run --backend trainium --doctor before downloading.')
        paths = assets.trained_model_files(args.checkpoint) if args.checkpoint else {}
        cache_options = {'missing_hint':'Run without --offline to download.'}
        if args.backend == 'trainium':
            cache_options['verification_cache'] = args.cache_dir/'assets.json'
        if rows:
            paths.update(assets.prepare_assets(args.assets, rows, release['hf_runtime_commit'], args.offline, **cache_options))
        if examples:
            example = assets.resource('examples.json')[args.example or 'robot']
            revision = example.get('hf_revision', release['hf_runtime_commit'])
            paths.update(assets.prepare_assets(args.assets, examples, revision, args.offline, **cache_options))
        if args.download_only:
            print(f'Assets ready: {(args.checkpoint or args.assets).resolve()}')
            return 0
        videos, config = generate(args, paths, prompt, sources, references)
        for video in videos:
            print(f'Video: {Path(video).resolve()}', flush=True)
        print(f'Inference configuration: {config.resolve()}', flush=True)
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(f'Model run failed: {exc}', file=sys.stderr)
        if isinstance(exc, ImportError):
            print('Use the model environment and installation steps in model/README.md; '
                  'then run python model/run.py --doctor.', file=sys.stderr)
        return 2
