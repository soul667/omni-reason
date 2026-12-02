"""Request-specific rectangular masks expressed as unmasked SDPA calls."""
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from ._vendor.reason.model.transformer.attention import sdpa_attention


def rectangular_groups(batch):
    mask = batch.attention_mask
    if mask is None:
        from ._vendor.reason.model.transformer.attention import dense_mask_from_bounds
        mask = dense_mask_from_bounds((batch.bound_min, batch.bound_max), batch.tokens.shape[1])
    mask = mask.detach().cpu()
    if mask.dtype != torch.bool or mask.shape[:2] != (1, 1):
        raise ValueError('Block attention requires a single boolean packed mask')
    rows = mask[0, 0]
    groups = []
    start = 0
    while start < len(rows):
        keys = rows[start].nonzero().flatten()
        if not len(keys):
            raise ValueError('Empty attention rows are unsupported')
        left, right = int(keys[0]), int(keys[-1])+1
        if not rows[start, left:right].all():
            raise ValueError('Nonrectangular attention row')
        end = start+1
        while end < len(rows) and torch.equal(rows[end], rows[start]):
            end += 1
        groups.append((start,end,left,right))
        start=end
    return tuple(groups)


@contextmanager
def block_attention(model, batch):
    groups = rectangular_groups(batch)
    length = batch.tokens.shape[1]
    def attend(q,k,v,mask=None,causal=False,bounds=None):
        if q.shape[-2] == length and k.shape[-2] == length and not causal:
            return torch.cat([F.scaled_dot_product_attention(q[:,:,a:b],k[:,:,c:d],v[:,:,c:d])
                              for a,b,c,d in groups], dim=2)
        return sdpa_attention(q,k,v,mask=mask,causal=causal,bounds=bounds)
    previous = [block.attn.attend for block in model.blocks]
    try:
        for block in model.blocks:
            block.attn.attend=attend
        yield
    finally:
        for block, original in zip(model.blocks, previous):
            block.attn.attend=original
