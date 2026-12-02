"""Small real INT8 execution test, including CPU/CUDA staging (no model download)."""
import copy
from types import SimpleNamespace
import torch
from omni_reason.quantization import apply_quantization

torch.manual_seed(42)
model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.GELU(),
                            torch.nn.Linear(256, 128)).to(dtype=torch.bfloat16).eval()
x = torch.randn(4, 128, dtype=torch.bfloat16)
with torch.inference_mode():
    expected = model(x)
pipe = SimpleNamespace(transformer=copy.deepcopy(model), clear_prompt_cache=lambda: None)
report = apply_quantization(pipe, 'int8')
assert report['components']['transformer']['linear_layers'] == 2
assert type(pipe.transformer[0].weight) is not torch.nn.Parameter
with torch.inference_mode():
    for device in ('cpu', 'cuda', 'cpu', 'cuda'):
        with torch.inference_mode(False):
            pipe.transformer.to(device)
        actual = pipe.transformer(x.to(device)).cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.1)
print({'status': 'PASS', 'scope': 'small linear model CPU/CUDA staging, not full model', **report})

from omni_reason import OmniReasonTransformer, OmniReasonScheduler
from omni_reason._vendor.reason.inference.sample import sample
from omni_reason._vendor.reason.model.transformer.patchify import patch_coords
from omni_reason.optimization import sampling_model

torch.manual_seed(91)
model = OmniReasonTransformer(dim=64, layers=2, heads=4, head_dim=16,
    in_channels=16, out_channels=16, caption_dim=40).eval()
with torch.no_grad():
    for parameter in model.parameters():
        parameter.normal_(std=0.08)
pipe = SimpleNamespace(transformer=copy.deepcopy(model), clear_prompt_cache=lambda: None)
apply_quantization(pipe, 'int8')
mask = torch.ones(1, 1, 12, 12, dtype=torch.bool)
mask[:, :, :4, 4:] = False
batch = SimpleNamespace(tokens=torch.randn(1, 12, 16), positions=patch_coords(1, 3, 4),
    context=torch.randn(1, 7, 40), context_mask=None,
    denoise_mask=torch.tensor([[0.]*4+[1.]*8]), roles=torch.tensor([[1]*4+[0]*8]),
    role_position_ids=torch.zeros(1, 12, dtype=torch.long),
    alignments=torch.zeros(1, 12, dtype=torch.long),
    modality_ids=torch.zeros(1, 12, dtype=torch.long),
    bound_min=torch.zeros(1, 12, dtype=torch.long),
    bound_max=torch.tensor([[4]*4+[12]*8]), attention_mask=mask)
args = dict(steps=5, mask=mask, context=batch.context, context_mask=None,
    structural={k:getattr(batch,k) for k in ('roles','role_position_ids','alignments','modality_ids')},
    bounds=(batch.bound_min,batch.bound_max), cfg_scale=1.5, scheduler=OmniReasonScheduler())
with torch.inference_mode():
    expected = sample(model, batch.tokens, batch.positions, batch.denoise_mask, **args)
    for mode in ('reference', 'reuse', 'fast'):
        with sampling_model(pipe.transformer, batch, mode) as candidate:
            actual = sample(candidate, batch.tokens, batch.positions, batch.denoise_mask, **args)
        assert torch.isfinite(actual).all()
        assert torch.equal(actual[:, :4], batch.tokens[:, :4])
        torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.15)
        print({'status': 'PASS', 'scope': 'tiny real transformer INT8 sampler', 'mode': mode,
               'max_absolute_error': (actual-expected).abs().max().item()})
