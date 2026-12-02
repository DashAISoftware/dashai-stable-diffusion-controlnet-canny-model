from typing import Any, List, Optional, Tuple

from kink import di

from DashAI.back.converters.hugging_face.pretrained_tool import (
    device_field,
    torch_device,
)
from DashAI.back.core.schema_fields import (
    float_field,
    int_field,
    schema_field,
    string_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.core.utils import MultilingualString
from DashAI.back.dependencies.downloads.downloadable import (
    HFDownloadableMixin,
    ProgressReporter,
)
from DashAI.back.models.controlnet_model import ControlNetModel
from DashAI.back.models.hugging_face.diffusion_memory import (
    GpuMemoryModeField,
    place_pipeline,
)


def negative_prompt_field():
    return schema_field(
        string_field(),
        placeholder="",
        description=(
            "Text describing what to keep out of the image. Leave it empty to skip it."
        ),
        alias=MultilingualString(
            en="Negative prompt",
            es="Prompt negativo",
            pt="Prompt negativo",
            de="Negativer Prompt",
            zh="负向提示词",
        ),
    )


def steps_field(default: int):
    return schema_field(
        int_field(ge=1, le=100),
        placeholder=default,
        description=(
            "Number of denoising steps. More steps refine the image but take longer."
        ),
        alias=MultilingualString(
            en="Inference steps",
            es="Pasos de inferencia",
            pt="Passos de inferência",
            de="Inferenzschritte",
            zh="推理步数",
        ),
    )


def guidance_field(default: float):
    return schema_field(
        float_field(ge=0.0, le=20.0),
        placeholder=default,
        description="How strongly the image follows the prompt.",
        alias=MultilingualString(
            en="Guidance scale",
            es="Escala de guía",
            pt="Escala de orientação",
            de="Führungsskala",
            zh="引导比例",
        ),
    )


def conditioning_field(default: float):
    return schema_field(
        float_field(ge=0.0, le=2.0),
        placeholder=default,
        description=(
            "How closely the image follows the Canny edges of the input image. "
            "Lower values give the prompt more freedom."
        ),
        alias=MultilingualString(
            en="ControlNet conditioning scale",
            es="Escala de condicionamiento ControlNet",
            pt="Escala de condicionamento ControlNet",
            de="ControlNet-Konditionierungsskala",
            zh="ControlNet 条件缩放系数",
        ),
    )


def images_field():
    return schema_field(
        int_field(ge=1, le=4),
        placeholder=1,
        description="Number of images generated for each prompt.",
        alias=MultilingualString(
            en="Images per prompt",
            es="Imágenes por prompt",
            pt="Imagens por prompt",
            de="Bilder pro Prompt",
            zh="每个提示词的图像数",
        ),
    )


def seed_field():
    return schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Seed for reproducible images. A negative value draws a new seed on "
            "every run."
        ),
        alias=MultilingualString(
            en="Seed",
            es="Semilla",
            pt="Semente",
            de="Seed",
            zh="随机种子",
        ),
    )


class StableDiffusionControlNetCannySchema(BaseSchema):
    """Parameters of Stable Diffusion 3.5 Large Canny ControlNet, card defaults."""

    negative_prompt: Optional[negative_prompt_field()] = None
    num_inference_steps: steps_field(50)
    guidance_scale: guidance_field(3.5)
    controlnet_conditioning_scale: conditioning_field(0.8)
    num_images_per_prompt: images_field()
    seed: seed_field()
    device: device_field()
    gpu_memory_mode: GpuMemoryModeField = "auto"


def sd3_canny_image_processor() -> Any:
    """Build the image processor the Canny ControlNet model card uses.

    Returns
    -------
    diffusers.image_processor.VaeImageProcessor
        Processor that feeds the edge map without normalization.
    """
    from diffusers.image_processor import VaeImageProcessor

    class SD3CannyImageProcessor(VaeImageProcessor):
        def __init__(self) -> None:
            super().__init__(do_normalize=False)

        def preprocess(self, image, **kwargs):
            image = super().preprocess(image, **kwargs)
            return image * 255 * 0.5 + 0.5

        def postprocess(self, image, do_denormalize=True, **kwargs):
            do_denormalize = [True] * image.shape[0]
            return super().postprocess(image, **kwargs, do_denormalize=do_denormalize)

    return SD3CannyImageProcessor()


class StableDiffusion35ControlNetGenerationModel(HFDownloadableMixin, ControlNetModel):
    """Shared Stable Diffusion 3.5 ControlNet logic; each subclass fixes its repos."""

    REQUIRED_CREDENTIALS = ["HuggingFaceCredential"]
    HF_IGNORE_PATTERNS = [
        *HFDownloadableMixin.HF_IGNORE_PATTERNS,
        "sd3.5_large.safetensors",
        "text_encoders/*",
        "*.fp16*",
        "*.png",
        "*.jpg",
        "*example_workflow.json",
    ]
    PIPELINE_REPO: str = ""
    CONTROLNET_REPO: str = ""
    MAX_SEQUENCE_LENGTH: int = 77
    MAX_IMAGE_SIDE: int = 1024
    SIZE_MULTIPLE: int = 16
    CANNY_LOW_THRESHOLD: int = 100
    CANNY_HIGH_THRESHOLD: int = 200

    @classmethod
    def hf_repos(cls) -> List[Tuple[str, str]]:
        """Return the base pipeline repo and the ControlNet repo.

        Returns
        -------
        list of tuple of (str, str)
            Both repos, or an empty list when no checkpoint is set.
        """
        if not cls.PIPELINE_REPO:
            return []
        return [(cls.PIPELINE_REPO, "model"), (cls.CONTROLNET_REPO, "model")]

    @classmethod
    def apply_credentials(cls) -> None:
        """Push every required credential into its SDK."""
        registry = di["component_registry"]
        for name in cls.REQUIRED_CREDENTIALS:
            registry[name]["class"]().apply()

    @classmethod
    def download(cls, report: Optional[ProgressReporter] = None) -> None:
        """Apply the Hugging Face credential, then download both checkpoints.

        Parameters
        ----------
        report : ProgressReporter, optional
            Progress callback forwarded to the mixin.
        """
        cls.apply_credentials()
        super().download(report)

    @classmethod
    def canny_image(cls, image: Any) -> Any:
        """Extract the Canny edge map used as the control image.

        Parameters
        ----------
        image : PIL.Image.Image
            Input image.

        Returns
        -------
        PIL.Image.Image
            RGB edge map scaled to at most ``MAX_IMAGE_SIDE`` pixels on its long
            side, with both sides a multiple of ``SIZE_MULTIPLE``.
        """
        import cv2
        import numpy as np
        from PIL import Image

        rgb = image.convert("RGB")
        longest = max(rgb.size)
        target = min(longest, cls.MAX_IMAGE_SIDE)
        step = cls.SIZE_MULTIPLE
        width = max(step, rgb.width * target // longest // step * step)
        height = max(step, rgb.height * target // longest // step * step)
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
        gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, cls.CANNY_LOW_THRESHOLD, cls.CANNY_HIGH_THRESHOLD)
        return Image.fromarray(cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB))

    def __init__(self, **kwargs: Any) -> None:
        """Load the pipeline from the component folder or the Hub.

        Parameters
        ----------
        **kwargs
            Values validated against the variant schema.
        """
        import torch
        from diffusers import SD3ControlNetModel, StableDiffusion3ControlNetPipeline

        kwargs = self.validate_and_transform(kwargs)
        self.device = torch_device(kwargs["device"])
        pipeline_source = self._local_or_repo(self.PIPELINE_REPO)
        controlnet_source = self._local_or_repo(self.CONTROLNET_REPO)
        if (
            pipeline_source == self.PIPELINE_REPO
            or controlnet_source == self.CONTROLNET_REPO
        ):
            self.apply_credentials()
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        controlnet = SD3ControlNetModel.from_pretrained(
            controlnet_source, torch_dtype=dtype
        )
        pipeline = StableDiffusion3ControlNetPipeline.from_pretrained(
            pipeline_source, controlnet=controlnet, torch_dtype=dtype
        )
        pipeline.image_processor = sd3_canny_image_processor()
        self.pipeline = place_pipeline(pipeline, self.device, kwargs["gpu_memory_mode"])
        self.negative_prompt = kwargs["negative_prompt"]
        self.num_inference_steps = kwargs["num_inference_steps"]
        self.guidance_scale = kwargs["guidance_scale"]
        self.controlnet_conditioning_scale = kwargs["controlnet_conditioning_scale"]
        self.num_images_per_prompt = kwargs["num_images_per_prompt"]
        self.seed = kwargs["seed"]

    def generate(self, input: Tuple[Any, str]) -> List[Any]:
        """Generate images that follow the edges of an input image.

        Parameters
        ----------
        input : Tuple[PIL.Image.Image, str]
            Input image and text prompt.

        Returns
        -------
        List[Any]
            Generated PIL images.
        """
        import torch

        image, prompt = input[0], input[1]
        control_image = self.canny_image(image)
        generator = None
        if self.seed >= 0:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
        output = self.pipeline(
            prompt=prompt,
            negative_prompt=self.negative_prompt,
            control_image=control_image,
            controlnet_conditioning_scale=self.controlnet_conditioning_scale,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            width=control_image.width,
            height=control_image.height,
            num_images_per_prompt=self.num_images_per_prompt,
            max_sequence_length=self.MAX_SEQUENCE_LENGTH,
            generator=generator,
        )
        return output.images


class StableDiffusionControlNetCannyModel(StableDiffusion35ControlNetGenerationModel):
    """Stable Diffusion 3.5 Large with the Canny ControlNet from Stability AI."""

    SCHEMA = StableDiffusionControlNetCannySchema
    PIPELINE_REPO: str = "stabilityai/stable-diffusion-3.5-large"
    CONTROLNET_REPO: str = "stabilityai/stable-diffusion-3.5-large-controlnet-canny"
    DOWNLOAD_SIZE_BYTES: int = 36242444961
    DISPLAY_NAME: str = "Stable Diffusion 3.5 Large Canny ControlNet"
    DESCRIPTION: str = (
        "Stable Diffusion 3.5 Large with the Canny ControlNet by Stability AI: "
        "Canny edges extracted from the input image steer the generated image "
        "while the prompt sets its content. Stable Diffusion 3.5 Large is gated on "
        "Hugging Face: accept the license on the model page and add a HuggingFace "
        "credential before downloading. Stability AI Community License. Download "
        "of about 36.2 GB."
    )
