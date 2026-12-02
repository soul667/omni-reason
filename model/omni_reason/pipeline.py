"""Reusable video-to-video pipeline backed by the original Omni-Reason sampler."""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import BaseOutput
from . import settings

from omni_reason._vendor.reason.data.encode import GemmaTextEncoder, encode_media, patch_gemma_mask_value
from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType, build_example, collate
from omni_reason._vendor.reason.inference.pipeline import generate


@dataclass
class OmniReasonOutput(BaseOutput):
    """Float32 RGB pixels in (B, 3, F, H, W), approximately [-1, 1]."""
    frames: torch.Tensor
    paths: list


class OmniReasonPipeline(DiffusionPipeline):
    """Load once, then answer multiple video tasks with unchanged conditioning.

    This is a custom Omni-Reason pipeline, not the stock LTX2 pipeline. Text
    connectors stay on CPU to retain the reference computation. Use
    enable_model_cpu_offload() when Gemma and DiT cannot coexist on the GPU.
    """

    _exclude_from_cpu_offload = ["connectors"]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Resolve Hub files, then load installed Omni-Reason components locally.

        Diffusers' generic Hub downloader treats nonbuilt-in component libraries
        as remote Python code. These components come from this installed package;
        only model data is downloaded from the Hub.
        """
        location = pretrained_model_name_or_path
        if not Path(location).is_dir():
            from huggingface_hub import snapshot_download
            hub_keys = ("revision", "cache_dir", "token", "local_files_only",
                        "force_download", "proxies", "resume_download")
            hub_options = {name: kwargs.pop(name) for name in hub_keys if name in kwargs}
            from .assets import resource
            weights = resource("weights.json")
            if str(location) == weights["hf_repository"] and not hub_options.get("revision"):
                hub_options["revision"] = weights["hf_runtime_commit"]
            folders = ("transformer", "vae", "text_encoder", "tokenizer", "connectors", "scheduler")
            location = snapshot_download(str(location),
                allow_patterns=["model_index.json", "NOTICE", "LICENSES.md", "licenses/*"] + [name + "/*" for name in folders],
                **hub_options)
            kwargs["local_files_only"] = True
        return super().from_pretrained(location, **kwargs)

    def save_pretrained(self, save_directory, **kwargs):
        from .notices import install
        install(save_directory)
        return super().save_pretrained(save_directory, **kwargs)

    def __init__(self, transformer, vae, text_encoder, tokenizer, connectors, scheduler,
                 fps=24.0, null_ref=(8, 14), pad_to=0,
                 pad_to_buckets=(1008, 2704, 3696), ref_offset_sec=2.0, offset_step=1.0):
        super().__init__()
        self.register_modules(transformer=transformer, vae=vae, text_encoder=text_encoder,
                              tokenizer=tokenizer, connectors=connectors, scheduler=scheduler)
        self.register_to_config(fps=fps, null_ref=list(null_ref), pad_to=pad_to,
                                pad_to_buckets=list(pad_to_buckets),
                                ref_offset_sec=ref_offset_sec, offset_step=offset_step)
        self._run_device = torch.device("cpu")
        self._offload = False
        self._prompt_cache = OrderedDict()
        patch_gemma_mask_value()

    def to(self, device=None, dtype=None, **kwargs):
        """Place inference models together; preserve CPU text preprocessing."""
        if isinstance(device, torch.dtype):
            dtype, device = device, None
        if dtype not in (None, torch.bfloat16):
            raise ValueError("This release validates bfloat16 model weights only.")
        if kwargs:
            raise TypeError("Unsupported placement arguments: " + ", ".join(kwargs))
        self._run_device = torch.device(device) if device is not None else self._run_device
        self.clear_prompt_cache()
        self._offload = False
        for component in (self.transformer, self.vae, self.text_encoder):
            component.to(device=self._run_device, dtype=dtype).eval().requires_grad_(False)
        self.connectors.to(device="cpu", dtype=dtype).eval().requires_grad_(False)
        return self

    def enable_model_cpu_offload(self, gpu_id=0, device="cuda"):
        """Stage whole Gemma/DiT models, retaining them on CPU between uses."""
        self._run_device = torch.device(device, gpu_id) if ":" not in str(device) else torch.device(device)
        self.clear_prompt_cache()
        for component in (self.transformer, self.vae, self.text_encoder, self.connectors):
            component.to("cpu").eval().requires_grad_(False)
        self._offload = True
        return self

    def clear_prompt_cache(self):
        """Discard retained instruction encodings after editing text components."""
        self._prompt_cache = OrderedDict()

    @torch.inference_mode(False)
    def _stage(self, text=False):
        if self._offload:
            inactive = self.transformer if text else self.text_encoder
            active = self.text_encoder if text else self.transformer
            if active.device != self._run_device:
                inactive.to("cpu")
                torch.cuda.empty_cache()
                active.to(self._run_device)
            self.vae.to(self._run_device)

    @torch.inference_mode()
    def prepare(self, prompt, sources, references=(), *, num_frames=settings.FRAMES,
                height=settings.HEIGHT, width=settings.WIDTH, source_frames=None,
                reference_frames=None, source_start=0, reference_start=0):
        """Prepare a task once for repeated seeds/settings, without generating."""
        sources = [sources] if isinstance(sources, (str, Path)) else list(sources)
        references = [references] if isinstance(references, (str, Path)) else list(references)
        from .media_plan import media_plan
        windows = media_plan(num_frames, source_frames=source_frames,
                             reference_frames=reference_frames, source_start=source_start,
                             reference_start=reference_start)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty instruction")
        if not sources:
            raise ValueError("At least one source video is required")
        if num_frames < 1 or (num_frames - 1) % 8 or min(height, width) < 32 or height % 32 or width % 32:
            raise ValueError("Frames must be 8n+1; height and width must be positive multiples of 32")
        if self._run_device.type != "cuda":
            raise ValueError("Call .to('cuda') or .enable_model_cpu_offload() before generation")
        for name in list(sources) + list(references):
            if not Path(name).is_file():
                raise FileNotFoundError(name)
        # Cache exact instructions: whitespace is still input to the tokenizer.
        # Four CPU encodings allow alternating tasks without retaining any media
        # or depending on the shape of a previous source/reference video.
        prompt_key = prompt
        cache_hit = prompt_key in self._prompt_cache
        if cache_hit:
            encoded, refined_context = self._prompt_cache[prompt_key]
            self._prompt_cache.move_to_end(prompt_key)
            self._stage(text=False)
        else:
            self._stage(text=True)
            encoder = GemmaTextEncoder.__new__(GemmaTextEncoder)
            encoder.model = self.text_encoder
            encoder.tokenizer = self.tokenizer
            encoder.connector = self.connectors
            encoder.device = self._run_device
            encoder.pad_id = self.tokenizer.pad_token_id or 0
            encoded = encoder.encode(prompt)
        conditions = []
        for paths, role, alignment, window in (
                (references, RoleType.REF, AlignmentType.UNALIGNED, windows["reference"]),
                (sources, RoleType.SOURCE, AlignmentType.ALIGNED, windows["source"])):
            for path in paths:
                latent = encode_media(self.vae, path, window["num_frames"], [(height, width)],
                                      fps=self.config.fps, start=window["start"])
                conditions.append(Condition(latent, role=role, alignment=alignment))
        shape = ((num_frames - 1) // 8 + 1, height // 32, width // 32)
        example = build_example(
            torch.zeros(self.transformer.config.in_channels, *shape), conditions,
            text=encoded["video_prompt_embeds"].float(),
            text_mask=encoded["prompt_attention_mask"].float(),
            fps=self.config.fps, null_ref=tuple(self.config.null_ref) if self.config.null_ref else None,
            pad_to=self.config.pad_to or None, pad_to_buckets=list(self.config.pad_to_buckets) or None,
            ref_offset_sec=self.config.ref_offset_sec, offset_step=self.config.offset_step)
        batch = collate([example])
        if cache_hit:
            batch.context, batch.context_mask = refined_context, None
        else:
            batch.context, batch.context_mask = self.connectors.refine(batch.context, batch.context_mask)
            self._prompt_cache[prompt_key] = (encoded, batch.context.detach().clone())
            while len(self._prompt_cache) > 4:
                self._prompt_cache.popitem(last=False)
        self._stage(text=False)
        for name, value in vars(batch).items():
            if isinstance(value, torch.Tensor):
                dtype = self.transformer.dtype if name in ("tokens", "context") else value.dtype
                setattr(batch, name, value.to(device=self._run_device, dtype=dtype))
        return batch, shape

    @torch.inference_mode()
    def generate_prepared(self, prepared, *, num_inference_steps=settings.STEPS,
                          guidance_scale=settings.GUIDANCE_SCALE, seed=settings.SEED, output_dir=None,
                          optimization=settings.OPTIMIZATION):
        settings.validate_optimization(optimization)
        if num_inference_steps < 2 or guidance_scale < 0:
            raise ValueError("Use at least two inference steps and a nonnegative guidance scale")
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=False)
        self._stage(text=False)
        batch, shape = prepared
        from .optimization import sampling_model
        with sampling_model(self.transformer,batch,optimization) as model:
            pixels, paths = generate(model, self.vae, batch, shape,
                                     steps=num_inference_steps, cfg_scale=guidance_scale, seed=seed,
                                     scheduler=self.scheduler, output_dir=output_dir, fps=self.config.fps)
        return OmniReasonOutput(pixels, paths)

    @torch.inference_mode()
    def __call__(self, prompt, sources, references=(), *, num_frames=settings.FRAMES,
                 height=settings.HEIGHT, width=settings.WIDTH, num_inference_steps=settings.STEPS,
                 guidance_scale=settings.GUIDANCE_SCALE, seed=settings.SEED, output_dir=None,
                 optimization=settings.OPTIMIZATION, source_frames=None, reference_frames=None,
                 source_start=0, reference_start=0):
        settings.validate_optimization(optimization)
        if output_dir is not None and Path(output_dir).exists():
            raise FileExistsError(output_dir)
        prepared = self.prepare(prompt, sources, references, num_frames=num_frames, height=height, width=width,
                                source_frames=source_frames, reference_frames=reference_frames,
                                source_start=source_start, reference_start=reference_start)
        return self.generate_prepared(prepared, num_inference_steps=num_inference_steps,
                                      guidance_scale=guidance_scale, seed=seed, output_dir=output_dir,
                                      optimization=optimization)
