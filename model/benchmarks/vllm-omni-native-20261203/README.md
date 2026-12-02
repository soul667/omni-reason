# Native vLLM-Omni sample evidence

All videos here are generated model outputs, not ground truth. The source
checkpoint is `Omni-Reason/Omni-Reason-1` revision
`ad7ecffded453e2d09ede20fa0dc013bcf39ffd4`. Reference source code is
`hokindeng/omni-reason@1bd15db51f69e215bd903d4873ffe41cc9b9bf03`.
The native integration was exercised against vLLM 0.34.0, vLLM-Omni base
`c82879c8d712ff97d26faee80fc2b1001ae18eb9`, Torch 2.14.0+cu130,
Diffusers 0.42.0, and Transformers 5.22.0, using a single RTX A6000.

Input and prompt identities are the official robot and colorization examples
in `model/omni_reason/resources/examples.json` of the reference revision.
All use 25 frames, 448×256, 24 fps, seed 42, BF16, CFG 1.5. Native model-level
CPU offload selects both the DiT and text encoder, with TORCH_SDPA.

| Generated clip | Steps | Implementation |
| --- | ---: | --- |
| [Robot](media/robot.mp4) | 50 | Native vLLM-Omni |
| [Colorization](media/colorization.mp4) | 50 | Native vLLM-Omni |
| [Robot, short native](media/robot-2step-native.mp4) | 2 | Native vLLM-Omni |
| [Robot, short reference](media/robot-2step-reference.mp4) | 2 | Original pipeline; same A6000 and Torch runtime |
| [Robot, RTX 5880 reference](media/robot-50step-5880-reference.mp4) | 50 | Standalone reference, Torch 2.11+cu128 |
| [Colorization, RTX 5880 compiled](media/colorization-50step-5880-compiled.mp4) | 50 | Standalone compiled, Torch 2.11+cu128 |
| [Robot, A6000 native](media/robot-50step-a6000-native.mp4) | 50 | Native vLLM-Omni, matched GPU and runtime |
| [Robot, A6000 reference](media/robot-50step-a6000-reference.mp4) | 50 | Original pipeline, matched GPU and runtime |

The 2-step pair has exactly equal normalized floating pixels, MSE 0. The
50-step cross-platform comparisons use raw normalized tensors rather than
compressed video pixels: robot PSNR 48.34 dB, colorization 46.08 dB. The latter
uses a compiled reference; neither is a same-hardware 50-step parity or
semantic task-accuracy result. Shared-machine latency is not a speed claim.

On another A6000, the two completed 50-step native/reference pairs matched
normalized floating pixels exactly (both MSE 0 before encoding). See
[`matched.json`](matched.json) for the individual request timings. The third
native request failed when another process occupied 21.63 GiB, so only two
native requests completed; no matched warm median or speedup is claimed.

## Attribution

Robot clips are derived from the official tutorial's DROID example
(`Task_264_robot_masked_action_visualization_000001843`). Credit Alexander
Khazatsky et al. and the [DROID contributors](https://droid-dataset.github.io/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: temporal resampling, center crop, model-generated robot overlay and
video encoding. Colorization clips are derived from *Big Buck Bunny*,
copyright 2008 Blender Foundation / www.bigbuckbunny.org, selected film
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
[film source](https://peach.blender.org/about/). Changes: grayscale source,
RGB reference, model-generated colorization, crop and video encoding.
See the upstream [media credits](https://github.com/hokindeng/omni-reason/blob/main/assets/CREDITS.md).
These generated outputs do not imply endorsement by the source authors.
