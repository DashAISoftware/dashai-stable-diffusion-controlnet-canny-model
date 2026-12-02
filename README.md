# Stable Diffusion 3.5 Large Canny ControlNet for DashAI

This plugin adds one component to DashAI's ControlNet image generation task, `StableDiffusionControlNetCannyModel`, which pairs Stability AI's Stable Diffusion 3.5 Large with its Canny ControlNet. Canny edges extracted from the input image steer the layout of the generated image while the prompt sets its content. DashAI downloads both checkpoints into its own data folder and reads the Hugging Face token from its credentials.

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

`StableDiffusionControlNetCannyModel` uses one schema, `StableDiffusionControlNetCannySchema`. The defaults follow the [ControlNet model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny): 50 steps (the card recommends 50 to 60), `guidance_scale=3.5` and a ControlNet strength of 0.8.

| Name | Type | Default | Allowed range or choices | Meaning |
| --- | --- | --- | --- | --- |
| `negative_prompt` | string, optional | empty | any text | Text describing what to keep out of the image. Leave it empty to skip it. |
| `num_inference_steps` | integer | 50 | 1 to 100 | Number of denoising steps. More steps refine the image but take longer. |
| `guidance_scale` | float | 3.5 | 0 to 20 | How strongly the image follows the prompt. |
| `controlnet_conditioning_scale` | float | 0.8 | 0 to 2 | How closely the image follows the Canny edges of the input image. Lower values give the prompt more freedom. |
| `num_images_per_prompt` | integer | 1 | 1 to 4 | Number of images generated for each prompt. |
| `seed` | integer | -1 | any integer | Seed for reproducible images. A negative value draws a new seed on every run. |
| `device` | choice | first detected GPU, else CPU | `CPU` or a detected GPU | Device the model runs on. |
| `gpu_memory_mode` | choice | `auto` | `auto`, `full`, `model`, `sequential` | How much of the model is kept on the GPU. |

Fixed settings, as on the model card: the prompt is truncated to 77 tokens for the T5 encoder, and the Canny thresholds are 100 and 200.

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

## References

Models and code:

- Stability AI. *Stable Diffusion 3.5 Large*. Model card, Hugging Face, 2024. https://huggingface.co/stabilityai/stable-diffusion-3.5-large
- Stability AI. *Stable Diffusion 3.5 Large Controlnet, Canny*. Model card, Hugging Face, 2024. https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny
- Stability AI. *sd3.5*. Reference inference code for Stable Diffusion 3.5 and its ControlNets, GitHub, 2024. https://github.com/Stability-AI/sd3.5
- von Platen, P., Patil, S., Lozhkov, A., et al. *Diffusers: State-of-the-art diffusion models*. GitHub, 2022. https://github.com/huggingface/diffusers

Papers:

- Esser, P., Kulal, S., Blattmann, A., et al. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*. Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235, pages 12606 to 12633, 2024. https://proceedings.mlr.press/v235/esser24a.html (arXiv: https://arxiv.org/abs/2403.03206)
- Zhang, L., Rao, A., and Agrawala, M. *Adding Conditional Control to Text-to-Image Diffusion Models*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 3836 to 3847, 2023. https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html (arXiv: https://arxiv.org/abs/2302.05543)
- Canny, J. *A Computational Approach to Edge Detection*. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8(6), pages 679 to 698, 1986. https://doi.org/10.1109/TPAMI.1986.4767851

BibTeX, as published by PMLR, the CVF, the IEEE (through its DOI) and the diffusers repository:

```bibtex
@InProceedings{pmlr-v235-esser24a,
  title = 	 {Scaling Rectified Flow Transformers for High-Resolution Image Synthesis},
  author =       {Esser, Patrick and Kulal, Sumith and Blattmann, Andreas and Entezari, Rahim and M\"{u}ller, Jonas and Saini, Harry and Levi, Yam and Lorenz, Dominik and Sauer, Axel and Boesel, Frederic and Podell, Dustin and Dockhorn, Tim and English, Zion and Rombach, Robin},
  booktitle = 	 {Proceedings of the 41st International Conference on Machine Learning},
  pages = 	 {12606--12633},
  year = 	 {2024},
  editor = 	 {Salakhutdinov, Ruslan and Kolter, Zico and Heller, Katherine and Weller, Adrian and Oliver, Nuria and Scarlett, Jonathan and Berkenkamp, Felix},
  volume = 	 {235},
  series = 	 {Proceedings of Machine Learning Research},
  month = 	 {21--27 Jul},
  publisher =    {PMLR},
  pdf = 	 {https://raw.githubusercontent.com/mlresearch/v235/main/assets/esser24a/esser24a.pdf},
  url = 	 {https://proceedings.mlr.press/v235/esser24a.html}
}

@InProceedings{Zhang_2023_ICCV,
    author    = {Zhang, Lvmin and Rao, Anyi and Agrawala, Maneesh},
    title     = {Adding Conditional Control to Text-to-Image Diffusion Models},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {3836-3847}
}

@article{Canny_1986,
  title={A Computational Approach to Edge Detection},
  volume={PAMI-8},
  ISSN={0162-8828},
  url={http://dx.doi.org/10.1109/TPAMI.1986.4767851},
  DOI={10.1109/tpami.1986.4767851},
  number={6},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  publisher={Institute of Electrical and Electronics Engineers (IEEE)},
  author={Canny, John},
  year={1986},
  month=Nov,
  pages={679--698}
}

@misc{von-platen-etal-2022-diffusers,
  author = {Patrick von Platen and Suraj Patil and Anton Lozhkov and Pedro Cuenca and Nathan Lambert and Kashif Rasul and Mishig Davaadorj and Dhruv Nair and Sayak Paul and William Berman and Yiyi Xu and Steven Liu and Thomas Wolf},
  title = {Diffusers: State-of-the-art diffusion models},
  year = {2022},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/huggingface/diffusers}}
}
```

## License

The plugin code is released under the MIT license, see LICENSE.

The model weights have their own licenses:

- Stable Diffusion 3.5 Large: [Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/blob/main/LICENSE.md)
- Stable Diffusion 3.5 Large ControlNet Canny: [Stability AI Community License](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-controlnet-canny/blob/main/LICENSE.md)

Direct dependencies whose license differs from MIT, as declared in their package metadata:

- [diffusers](https://github.com/huggingface/diffusers): Apache 2.0
- [PyTorch](https://github.com/pytorch/pytorch) (`torch`): BSD 3 Clause; the wheels also bundle third party code under Apache 2.0 (some with the LLVM exception), BSD 2 Clause, BSL 1.0, ISC, MIT and Zlib
- [opencv-python](https://github.com/opencv/opencv-python): Apache 2.0 for the bundled OpenCV library; its packaging scripts are MIT
- [NumPy](https://github.com/numpy/numpy) (`numpy`): BSD 3 Clause, with bundled parts under 0BSD, MIT, Zlib and CC0 1.0
- [Pillow](https://github.com/python-pillow/Pillow): MIT CMU, the historical PIL license

DashAI itself is MIT.
