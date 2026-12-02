"""Request-local inference optimizations; model weights and sampling stay fixed."""
import torch
from contextlib import contextmanager
from . import settings
from omni_reason._vendor.reason.model.model import _text_attn_bias
from omni_reason._vendor.reason.model.transformer.rope import rope_freqs


class RequestCompute:
    def __init__(self, model, batch, *, cuda_graph_boundary=False):
        if model.training or getattr(model, '_sp_mesh', None) is not None:
            raise ValueError('Request optimization supports eval inference without SP only')
        self.model = model
        self.cuda_graph_boundary = cuda_graph_boundary
        dtype = model.patchify_proj.weight.dtype
        self.pe = rope_freqs(batch.positions, model.inner, model.heads, dtype=dtype)
        if getattr(model, '_tp_world', 1) != 1:
            raise ValueError('The public CUDA optimization does not implement tensor parallelism')
        self.structural = None
        if getattr(batch, 'roles', None) is not None:
            self.structural = model.structural(batch.roles, batch.role_position_ids,
                batch.alignments, batch.modality_ids).to(dtype)
        self.original_context = batch.context
        self.context, self.context_bias = batch.context, None
        context_mask = batch.context_mask
        if self.context is not None:
            if model.text_pad is not None:
                self.context, context_mask = model.text_pad(self.context, context_mask)
            if context_mask is not None:
                self.context_bias = _text_attn_bias(context_mask, dtype)
        self.last_tokens = self.last_timesteps = None
        self.shared = None
        self.forward_calls = self.step_preparations = 0

    def _prepare_step(self, tokens, timesteps):
        model = self.model
        x = model.patchify_proj(tokens)
        if self.structural is not None:
            x = x + self.structural
        ada, t_emb = model.adaln(timesteps)
        if model.ada_layout == 'split':
            b, t, _ = ada.shape
            ada = ada.view(b, t, model.adaln.out.out_features // model.inner,
                           model.inner).permute(2, 0, 1, 3).contiguous()
        self.step_preparations += 1
        return x, ada, t_emb

    def __call__(self, tokens, timesteps, positions, mask=None, context=None,
                 context_mask=None, bounds=None, **structural):
        if self.cuda_graph_boundary:
            torch.compiler.cudagraph_mark_step_begin()
        if tokens is not self.last_tokens or timesteps is not self.last_timesteps:
            self.shared = self._prepare_step(tokens, timesteps)
            self.last_tokens, self.last_timesteps = tokens, timesteps
        x, ada, t_emb = self.shared
        ctx = ctx_bias = prompt_ada = None
        if context is not None:
            if context is not self.original_context:
                raise ValueError('Request context changed; construct a new request')
            ctx, ctx_bias = self.context, self.context_bias
            prompt_ada, _ = self.model.prompt_adaln(timesteps.amax(dim=1))
            prompt_ada = prompt_ada.view(prompt_ada.shape[0], 1, -1)
        for block in self.model.blocks:
            x = block(x, ada, self.pe, mask, ctx, ctx_bias, bounds, prompt_ada)
        shift, scale = (self.model.scale_shift_table[None, None] + t_emb[:, :, None]).unbind(2)
        x = self.model.norm_out(x) * (1 + scale) + shift
        result = self.model.proj_out(x)
        self.forward_calls += 1
        # Own output storage before a later graph iteration can recycle its pool.
        return result.clone() if self.cuda_graph_boundary else result


"""Exact dependency-based unconditional conditioning-prefix reuse (experimental).

Clean condition queries cannot attend target keys, and their timesteps are zero.
With the text channel CLOSED their per-layer keys/values are thus step-invariant.
The conditioned CFG path still recomputes all tokens and prompt modulation.
Changed GEMM shapes can change floating-point rounding; task validation required.
"""
import torch
import torch.nn.functional as F
from omni_reason._vendor.reason.model.transformer.transformer import rms,_apply_head_gate
from omni_reason._vendor.reason.model.transformer.rope import apply_rope


class PrefixBlock(torch.nn.Module):
    def __init__(self, block, prefix):
        super().__init__();self.block=block;self.prefix=prefix

    def forward(self,x,ada,pe,mask,bounds,static_k=None,static_v=None):
        block=self.block;attn=block.attn
        shift,scale,gate=block._ada(ada,slice(0,3))
        z=rms(x,block.eps)*(1+scale)+shift
        q=attn.q_norm(attn.to_q(z));k=attn.k_norm(attn.to_k(z));v=attn.to_v(z)
        q,k=apply_rope(q,*pe,attn.heads),apply_rope(k,*pe,attn.heads)
        b,t,_=q.shape
        q,k,v=(u.view(b,t,attn.heads,-1).transpose(1,2) for u in (q,k,v))
        if static_k is None:
            static_k=k[:,:,:self.prefix].contiguous().clone()
            static_v=v[:,:,:self.prefix].contiguous().clone()
        else:
            k=torch.cat((static_k,k),2);v=torch.cat((static_v,v),2)
        o=attn.attend(q,k,v,mask=mask,bounds=bounds)
        o=o.transpose(1,2).reshape(b,t,-1)
        o=_apply_head_gate(o,z,attn.to_gate_logits,attn.heads)
        x=x+gate*attn.to_out(o)
        shift,scale,gate=block._ada(ada,slice(3,6))
        x=x+gate*block.ff(rms(x,block.eps)*(1+scale)+shift)
        return x,static_k,static_v


class StaticPrefixRequest(RequestCompute):
    def __init__(self,model,batch,*,compiled_backend=None,unmasked_target=False):
        super().__init__(model,batch)
        mask=batch.denoise_mask.detach().cpu()
        if mask.shape[0]!=1 or not ((mask==0)|(mask==1)).all():
            raise ValueError('Fast computation requires one binary-mask example; use reuse for other packing')
        target=mask[0].nonzero().flatten()
        if not len(target):raise ValueError('No target')
        self.prefix=int(target[0]);self.length=mask.shape[1]
        if self.prefix==0 or not torch.equal(target,torch.arange(self.prefix,self.length)):
            raise ValueError('Expected nonempty clean prefix and contiguous final target')
        dense=batch.attention_mask
        if dense is not None:
            if dense.dtype!=torch.bool or dense[:,:,:self.prefix,self.prefix:].any().item():
                raise ValueError('Static prefix must never attend the changing target')
        elif batch.bound_max is None or (batch.bound_max[:,:self.prefix]>self.prefix).any().item():
            raise ValueError('Missing proven condition-target attention isolation')
        self.unmasked_target=unmasked_target
        if unmasked_target:
            if dense is not None:
                all_keys=bool(dense[:,:,self.prefix:,:].all().item())
            else:
                all_keys=bool((batch.bound_min[:,self.prefix:]==0).all().item() and
                              (batch.bound_max[:,self.prefix:]==self.length).all().item())
            if not all_keys:raise ValueError('Unmasked target requires every target query to attend every key')
        self.prefix_blocks=[PrefixBlock(block,self.prefix).eval() for block in model.blocks]
        if compiled_backend:
            for block in self.prefix_blocks:block.compile(backend=compiled_backend,dynamic=False)
        self.prefix_kv=[None]*len(self.prefix_blocks)
        self.cached=False

    def __call__(self,tokens,timesteps,positions,mask=None,context=None,context_mask=None,bounds=None,**structural):
        if context is not None:
            return super().__call__(tokens,timesteps,positions,mask,context,context_mask,bounds,**structural)
        if tokens is not self.last_tokens or timesteps is not self.last_timesteps:
            self.shared=self._prepare_step(tokens,timesteps)
            self.last_tokens,self.last_timesteps=tokens,timesteps
        x,ada,t_emb=self.shared;pe=self.pe
        if self.cached:
            x=x[:,self.prefix:];t_emb=t_emb[:,self.prefix:]
            ada=ada[:,:,self.prefix:] if ada.ndim==4 else ada[:,self.prefix:]
            pe=tuple(value[:,:,self.prefix:] for value in pe)
            if mask is not None:mask=mask[:,:,self.prefix:,:]
            if bounds is not None:bounds=tuple(value[:,self.prefix:] for value in bounds)
            if self.unmasked_target:mask=bounds=None
        for i,block in enumerate(self.prefix_blocks):
            cached=self.prefix_kv[i]
            x,k,v=block(x,ada,pe,mask,bounds,*(cached if cached is not None else (None,None)))
            if cached is None:self.prefix_kv[i]=(k,v)
        shift,scale=(self.model.scale_shift_table[None,None]+t_emb[:,:,None]).unbind(2)
        result=self.model.proj_out(self.model.norm_out(x)*(1+scale)+shift)
        if self.cached:result=F.pad(result,(0,0,self.prefix,0))
        self.cached=True;self.forward_calls+=1
        return result


@contextmanager
def sampling_model(model,batch,mode=settings.OPTIMIZATION):
    """Own per-request state and restore existing compilation after this call.

    reuse retains every token computation and only shares identical work.
    fast also skips the step-invariant unconditional condition prefix.
    compiled additionally fuses block operations, with first-shape startup cost.
    Fast/compiled paths preserve weights and the algorithm, not bitwise rounding.
    """
    settings.validate_optimization(mode)
    if mode=='block-compiled':
        from .block_attention import block_attention
        with block_attention(model,batch), sampling_model(model,batch,'compiled') as optimized:
            yield optimized
    elif mode=='reference':
        yield model
    elif mode=='reuse':
        yield RequestCompute(model,batch)
    elif mode=='fast':
        yield StaticPrefixRequest(model,batch)
    else:
        if not hasattr(torch._dynamo.config,'recompile_limit'):
            raise ValueError('Compiled mode requires the documented PyTorch2.11 runtime')
        previous=[block._compiled_call_impl for block in model.blocks]
        try:
            with torch._dynamo.config.patch(recompile_limit=128):
                for block in model.blocks:
                    block.compile(backend='inductor',mode='default',fullgraph=True,dynamic=False)
                yield StaticPrefixRequest(model,batch,compiled_backend='inductor',unmasked_target=True)
        finally:
            for block,original in zip(model.blocks,previous):block._compiled_call_impl=original
