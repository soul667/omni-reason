"""Opt-in experimental weight-only quantization; original files stay unchanged."""

MODES = ('none', 'int8')
TARGETS = ('transformer', 'text_encoder', 'both')


def apply_quantization(pipe, mode='none', target='transformer'):
    if mode not in MODES or target not in TARGETS:
        raise ValueError('Unsupported quantization mode or target')
    report = {'mode': mode, 'target': target, 'components': {}}
    if mode == 'none':
        return report
    import torch
    import torchao
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    names = TARGETS[:2] if target == 'both' else (target,)
    # Stage on CPU before placement: avoids allocating the full BF16 model on GPU.
    for name in names:
        component = getattr(pipe, name)
        if any(p.device.type != 'cpu' for p in component.parameters()):
            raise ValueError('Quantize immediately after loading, before CUDA placement')
    for name in names:
        component = getattr(pipe, name)
        component.eval().requires_grad_(False)
        selected = [key for key, module in component.named_modules()
                    if isinstance(module, torch.nn.Linear)]
        if not selected:
            raise ValueError(f'No linear layers found in {name}')
        quantize_(component, Int8WeightOnlyConfig())
        report['components'][name] = {'linear_layers': len(selected)}
    pipe.clear_prompt_cache()
    report['torchao_version'] = torchao.__version__
    return report
