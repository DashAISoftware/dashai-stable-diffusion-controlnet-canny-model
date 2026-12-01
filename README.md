# Stable Diffusion 3.5 Large Canny ControlNet for DashAI

This plugin adds Stability AI's Stable Diffusion 3.5 Large with its Canny ControlNet to DashAI's ControlNet image generation task. Canny edges extracted from the input image steer the layout of the generated image while the prompt sets its content.

## Included models

| Component | Display name | Checkpoint | Download size | Hugging Face access |
| --- | --- | --- | --- | --- |
| `StableDiffusionControlNetCannyModel` | Stable Diffusion 3.5 Large Canny ControlNet | [stabilityai/stable-diffusion-3.5-large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) and [stabilityai/stable-diffusion-3.5-large-controlnet-canny](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny) | 36.2 GB | gated (ControlNet repo open) |

## Requirements

- DashAI 0.11.0 or newer.
- About 36.2 GB of free disk space for the weights.
- A CUDA GPU is strongly recommended. Loaded in half precision the weights take about 32 GB. With the `auto` GPU memory mode DashAI keeps everything on the GPU when about 37 GB of VRAM are free, moves one part at a time to the GPU (model offload) when about 20 GB are free, since the largest part is the 16.3 GB transformer, and otherwise streams the weights layer by layer (sequential offload), which is slow but runs on small GPUs.
- With offloading, system RAM must hold the weights that are not on the GPU.
- On CPU the weights load in full precision and generation is very slow.
- Control images are scaled down to at most 1024 pixels on their long side, and both sides are rounded down to a multiple of 16.

## Installation

Install the plugin from the Plugins page in DashAI, or install it into the Python environment that runs DashAI and restart DashAI:

```
pip install dashai_stable_diffusion_controlnet_canny_model
```

## Downloading the weights

Each model card in DashAI has a download control that does the same as `POST /api/v1/component/<Name>/download`, for example `POST /api/v1/component/StableDiffusionControlNetCannyModel/download`. The files go to `<DashAI data folder>/components/<ClassName>/`, for example `~/.DashAI/components/StableDiffusionControlNetCannyModel/stable-diffusion-3.5-large/`, one folder per repository. The same control deletes them. A session cannot start until the model is downloaded.

The download keeps only the files the diffusers pipeline reads: the original single file checkpoint, the `text_encoders` folder, the duplicate fp16 copies and the sample images are skipped.

## Hugging Face access

Stable Diffusion 3.5 Large is gated on Hugging Face; the ControlNet repository is open.

1. Sign in to Hugging Face and accept the license on the page of each gated model: [Stable Diffusion 3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large).
2. Create a read token in your Hugging Face settings.
3. In DashAI, open the credentials dialog and add the token under HuggingFace (the same as `POST /api/v1/credential/HuggingFaceCredential/auth` with body `{"key": "<token>"}`).

DashAI applies the token before downloading. A downloaded model loads from its local folder without the token or network access.

## Parameters

Defaults follow the [ControlNet model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny).

| Name | Description | Default | Allowed range |
| --- | --- | --- | --- |
| `negative_prompt` | Text describing what to keep out of the image. Leave it empty to skip it. | empty | any text, optional |
| `num_inference_steps` | Number of denoising steps. More steps refine the image but take longer. | 50 | 1 to 100 |
| `guidance_scale` | How strongly the image follows the prompt. | 3.5 | 0 to 20 |
| `controlnet_conditioning_scale` | How closely the image follows the Canny edges of the input image. Lower values give the prompt more freedom. | 0.8 | 0 to 2 |
| `num_images_per_prompt` | Number of images generated for each prompt. | 1 | 1 to 4 |
| `seed` | Seed for reproducible images. A negative value draws a new seed on every run. | -1 | any integer |
| `device` | Device used for generation. | first detected GPU, else CPU | CPU or a detected GPU |
| `gpu_memory_mode` | How much of the model is kept on the GPU. | `auto` | `auto`, `full`, `model`, `sequential` |

The prompt is truncated to 77 tokens for the T5 encoder, and the Canny thresholds are fixed at 100 and 200, as on the model card.

## Upgrading from 0.0.x

- The `huggingface_key` field is removed; a key stored in an old session is ignored.
- The component keeps its name, `StableDiffusionControlNetCannyModel`, so existing sessions still open. Download the weights (see Downloading the weights) before generating again; the new `gpu_memory_mode` field defaults to `auto`.
- New sessions start from the model card defaults: 50 steps, guidance 3.5, conditioning scale 0.8 (0.0.x used 15 steps, guidance 3.5, conditioning scale 1.0). Existing sessions keep their stored values.
- A seed of 0 is now a fixed seed; only negative seeds draw a new one, so an old session that stored 0 now repeats the same image.
- Add your Hugging Face token as a DashAI credential (see Hugging Face access) instead of a model parameter.
- Older versions loaded the weights from the global Hugging Face cache. Those copies under `~/.cache/huggingface/hub` are no longer used and can be deleted.

## Development

Run the tests and build the package from the plugin repository in its own virtual environment, never in DashAI's (Windows commands shown):

```
uv venv --python 3.12
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[test]"
.venv\Scripts\python -m pytest -q
uv build
```

The tests never download weights or build a real pipeline.

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- Stable Diffusion 3.5 Large: [Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/blob/main/LICENSE.md)
- Stable Diffusion 3.5 Large ControlNet Canny: [Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny/blob/main/LICENSE.md)
