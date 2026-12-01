from typing import Any, List, Optional, Tuple

from kink import di

from DashAI.back.core.schema_fields import (
    enum_field,
    float_field,
    int_field,
    schema_field,
    string_field,
)
from DashAI.back.core.schema_fields.base_schema import BaseSchema
from DashAI.back.dependencies.downloads.downloadable import (
    HFDownloadableMixin,
    ProgressReporter,
)
from DashAI.back.models.controlnet_model import ControlNetModel
from DashAI.back.models.hugging_face.diffusion_memory import (
    GpuMemoryModeField,
    place_pipeline,
)
from DashAI.back.models.utils import DEVICE_ENUM, DEVICE_PLACEHOLDER, DEVICE_TO_IDX


class StableDiffusionControlNetCannySchema(BaseSchema):
    """Schema for Stable Diffusion ControlNet with canny model."""

    negative_prompt: Optional[schema_field(
        string_field(),
        placeholder="",
        description="Text prompt for elements to avoid in the image.",
    )]  # type: ignore

    num_inference_steps: schema_field(
        int_field(ge=1),
        placeholder=15,
        description=(
            "Number of denoising steps. Higher usually leads to better quality but "
            "slower inference."
        ),
    )  # type: ignore

    guidance_scale: schema_field(
        float_field(ge=0.0),
        placeholder=3.5,
        description=(
            "How strongly the model follows the prompt. Higher = closer to prompt, "
            "but may reduce image quality."
        ),
    )  # type: ignore

    device: schema_field(
        enum_field(enum=DEVICE_ENUM),
        placeholder=DEVICE_PLACEHOLDER,
        description="Device for generation. Use GPU if available.",
    )  # type: ignore

    seed: schema_field(
        int_field(),
        placeholder=-1,
        description=(
            "Random seed for reproducibility. Use negative value for random seed."
        ),
    )  # type: ignore

    num_images_per_prompt: schema_field(
        int_field(ge=1),
        placeholder=1,
        description="Number of images to generate per prompt.",
    )  # type: ignore

    controlnet_conditioning_scale: schema_field(
        float_field(ge=0.0),
        placeholder=1.0,
        description=(
            "Scale for the ControlNet conditioning. Higher values make the model "
            "follow the controlnet more closely."
        ),
    )  # type: ignore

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
        scale = min(1.0, cls.MAX_IMAGE_SIDE / max(rgb.size))
        step = cls.SIZE_MULTIPLE
        width = max(step, int(rgb.width * scale) // step * step)
        height = max(step, int(rgb.height * scale) // step * step)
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
        device_index = DEVICE_TO_IDX.get(kwargs["device"], -1)
        self.device = f"cuda:{device_index}" if device_index >= 0 else "cpu"
        pipeline_source = self._local_or_repo(self.PIPELINE_REPO)
        controlnet_source = self._local_or_repo(self.CONTROLNET_REPO)
        if (
            pipeline_source == self.PIPELINE_REPO
            or controlnet_source == self.CONTROLNET_REPO
        ):
            self.apply_credentials()
        dtype = torch.float16 if device_index >= 0 else torch.float32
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
