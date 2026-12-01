from types import SimpleNamespace

import diffusers
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from DashAI.back.converters.hugging_face import pretrained_tool
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

Model = canny.StableDiffusionControlNetCannyModel
PIPELINE_REPO = "stabilityai/stable-diffusion-3.5-large"
CONTROLNET_REPO = "stabilityai/stable-diffusion-3.5-large-controlnet-canny"


def _make_repo_dir(root, repo_id):
    target = root / Model.__name__ / repo_id.split("/")[-1]
    target.mkdir(parents=True)
    (target / "model_index.json").write_text("{}")
    return target


@pytest.fixture
def fake_sd3(monkeypatch, fake_pipeline):
    loaded = {"controlnet": [], "pipeline": [], "placed": []}
    controlnet = object()

    def controlnet_from_pretrained(source, **kwargs):
        loaded["controlnet"].append((source, kwargs))
        return controlnet

    def pipeline_from_pretrained(source, **kwargs):
        loaded["pipeline"].append((source, kwargs))
        return fake_pipeline

    def place(pipeline, device, mode):
        loaded["placed"].append((device, mode))
        return pipeline

    monkeypatch.setattr(
        diffusers.SD3ControlNetModel, "from_pretrained", controlnet_from_pretrained
    )
    monkeypatch.setattr(
        diffusers.StableDiffusion3ControlNetPipeline,
        "from_pretrained",
        pipeline_from_pretrained,
    )
    monkeypatch.setattr(canny, "place_pipeline", place)
    return SimpleNamespace(loaded=loaded, controlnet=controlnet, pipeline=fake_pipeline)


def _model(**overrides):
    return Model(**{**schema_placeholder_defaults(Model), **overrides})


def test_missing_download_loads_from_the_hub_with_credentials(
    components_root, fake_credentials, fake_sd3
):
    _model(device="CPU")

    assert fake_credentials == ["HuggingFaceCredential"]
    assert fake_sd3.loaded["controlnet"] == [
        (CONTROLNET_REPO, {"torch_dtype": torch.float32})
    ]
    assert fake_sd3.loaded["pipeline"] == [
        (
            PIPELINE_REPO,
            {"controlnet": fake_sd3.controlnet, "torch_dtype": torch.float32},
        )
    ]
    assert fake_sd3.loaded["placed"] == [("cpu", "auto")]


def test_invalid_parameters_fail_before_loading(
    components_root, fake_credentials, fake_sd3
):
    with pytest.raises(ValidationError):
        _model(num_inference_steps=0)

    assert fake_sd3.loaded == {"controlnet": [], "pipeline": [], "placed": []}
    assert fake_credentials == []


def test_local_download_loads_without_credentials(
    components_root, fake_credentials, fake_sd3
):
    local_pipeline = _make_repo_dir(components_root, PIPELINE_REPO)
    local_controlnet = _make_repo_dir(components_root, CONTROLNET_REPO)

    model = _model()

    assert fake_credentials == []
    assert fake_sd3.loaded["controlnet"][0][0] == str(local_controlnet)
    assert fake_sd3.loaded["pipeline"][0][0] == str(local_pipeline)
    assert model.generate((Image.new("RGB", (64, 48)), "a cat")) == ["image"]


def test_partial_download_falls_back_to_the_hub_with_credentials(
    components_root, fake_credentials, fake_sd3
):
    local_pipeline = _make_repo_dir(components_root, PIPELINE_REPO)

    _model()

    assert fake_credentials == ["HuggingFaceCredential"]
    assert fake_sd3.loaded["pipeline"][0][0] == str(local_pipeline)
    assert fake_sd3.loaded["controlnet"][0][0] == CONTROLNET_REPO


def test_gpu_loads_in_half_precision(
    components_root, fake_credentials, fake_sd3, monkeypatch
):
    defaults = schema_placeholder_defaults(Model)
    monkeypatch.setattr(pretrained_tool, "DEVICE_TO_IDX", {defaults["device"]: 0})

    model = _model(gpu_memory_mode="model")

    assert model.device == "cuda:0"
    assert fake_sd3.loaded["controlnet"][0][1]["torch_dtype"] == torch.float16
    assert fake_sd3.loaded["pipeline"][0][1]["torch_dtype"] == torch.float16
    assert fake_sd3.loaded["placed"] == [("cuda:0", "model")]


def test_pipeline_uses_the_card_image_processor(
    components_root, fake_credentials, fake_sd3
):
    _model()

    assert type(fake_sd3.pipeline.image_processor).__name__ == "SD3CannyImageProcessor"
    assert fake_sd3.pipeline.image_processor.config.do_normalize is False


def test_generate_forwards_the_card_settings(
    components_root, fake_credentials, fake_sd3
):
    model = _model(negative_prompt="blurry")

    images = model.generate((Image.new("RGB", (1500, 900)), "a cat"))

    call = fake_sd3.pipeline.calls[0]
    assert images == ["image"]
    assert call["prompt"] == "a cat"
    assert call["negative_prompt"] == "blurry"
    assert call["controlnet_conditioning_scale"] == 0.8
    assert call["num_inference_steps"] == 50
    assert call["guidance_scale"] == 3.5
    assert call["num_images_per_prompt"] == 1
    assert call["max_sequence_length"] == 77
    assert call["control_image"].size == (1024, 608)
    assert (call["width"], call["height"]) == (1024, 608)
    assert call["generator"] is None


def test_missing_negative_prompt_is_none(components_root, fake_credentials, fake_sd3):
    _model().generate((Image.new("RGB", (64, 64)), "a cat"))

    assert fake_sd3.pipeline.calls[0]["negative_prompt"] is None


def test_seed_zero_builds_a_generator(components_root, fake_credentials, fake_sd3):
    _model(seed=0).generate((Image.new("RGB", (64, 64)), "a cat"))

    generator = fake_sd3.pipeline.calls[0]["generator"]
    assert isinstance(generator, torch.Generator)
    assert generator.initial_seed() == 0


def test_negative_seed_draws_a_new_one(components_root, fake_credentials, fake_sd3):
    _model(seed=-1).generate((Image.new("RGB", (64, 64)), "a cat"))

    assert fake_sd3.pipeline.calls[0]["generator"] is None


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1500, 900), (1024, 608)),
        ((1122, 800), (1024, 720)),
        ((300, 200), (288, 192)),
        ((10, 10), (16, 16)),
    ],
)
def test_canny_image_size(size, expected):
    edges = Model.canny_image(Image.new("RGB", size))

    assert edges.size == expected
    assert edges.mode == "RGB"


def test_canny_image_finds_edges():
    image = Image.new("RGB", (64, 64), "black")
    image.paste((255, 255, 255), (16, 16, 48, 48))

    edges = Model.canny_image(image.convert("L"))

    assert edges.mode == "RGB"
    assert {color for _, color in edges.getcolors()} == {(0, 0, 0), (255, 255, 255)}
