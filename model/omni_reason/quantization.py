"""Opt-in INT8 weight-only or FP8 dynamic quantization; original files stay unchanged."""

MODES = ('none', 'int8', 'fp8', 'fp8-ffn')
TARGETS = ('transformer', 'text_encoder', 'both')


def apply_quantization(pipe, mode='none', target='transformer'):
    if mode not in MODES or target not in TARGETS:
        raise ValueError('Unsupported quantization mode or target')
    if mode.startswith('fp8') and target != 'transformer':
        raise ValueError('FP8 is currently supported only for the transformer')
    report = {'mode': mode, 'target': target, 'components': {}}
    if mode == 'none':
        return report
    import torch
    if mode.startswith('fp8') and (not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9)):
        raise ValueError('FP8 inference requires an Ada or newer CUDA GPU (SM89+)')
    import torchao
    from torchao.quantization import Int8WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig, quantize_

    names = TARGETS[:2] if target == 'both' else (target,)
    # Stage on CPU before placement: avoids allocating the full BF16 model on GPU.
    for name in names:
        component = getattr(pipe, name)
        if any(p.device.type != 'cpu' for p in component.parameters()):
            raise ValueError('Quantize immediately after loading, before CUDA placement')
    for name in names:
        component = getattr(pipe, name)
        component.eval().requires_grad_(False)
        def select(module, key):
            return isinstance(module, torch.nn.Linear) and (mode != 'fp8-ffn' or '.ff.' in key)
        selected = [key for key, module in component.named_modules() if select(module, key)]
        if not selected:
            raise ValueError(f'No linear layers found in {name}')
        if mode == 'int8':
            config = Int8WeightOnlyConfig()
        else:
            config = Float8DynamicActivationFloat8WeightConfig()
        if mode == 'fp8-ffn':
            quantize_(component, config, filter_fn=select)
        else:
            quantize_(component, config)
        report['components'][name] = {'linear_layers': len(selected)}
    pipe.clear_prompt_cache()
    report['torchao_version'] = torchao.__version__
    return report
