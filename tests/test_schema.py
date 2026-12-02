import pytest
from pydantic import ValidationError

from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.models.utils import DEVICE_PLACEHOLDER

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

Model = canny.StableDiffusionControlNetCannyModel
PLACEHOLDERS = {
    "num_inference_steps": 50,
    "guidance_scale": 3.5,
    "controlnet_conditioning_scale": 0.8,
    "num_images_per_prompt": 1,
    "seed": -1,
    "device": DEVICE_PLACEHOLDER,
    "gpu_memory_mode": "auto",
}
OUT_OF_BOUNDS = [
    ("num_inference_steps", 0),
    ("num_inference_steps", 101),
    ("guidance_scale", -0.1),
    ("guidance_scale", 20.1),
    ("controlnet_conditioning_scale", -0.1),
    ("controlnet_conditioning_scale", 2.1),
    ("num_images_per_prompt", 0),
    ("num_images_per_prompt", 5),
    ("gpu_memory_mode", "half"),
]
LABELS = {
    "negative_prompt": "Negative prompt",
    "num_inference_steps": "Inference steps",
    "guidance_scale": "Guidance scale",
    "controlnet_conditioning_scale": "ControlNet conditioning scale",
    "num_images_per_prompt": "Images per prompt",
    "seed": "Seed",
    "device": "Device",
    "gpu_memory_mode": "GPU memory mode",
}
AT_BOUNDS = [
    ("num_inference_steps", 1),
    ("num_inference_steps", 100),
    ("guidance_scale", 0.0),
    ("guidance_scale", 20.0),
    ("controlnet_conditioning_scale", 0.0),
    ("controlnet_conditioning_scale", 2.0),
    ("num_images_per_prompt", 1),
    ("num_images_per_prompt", 4),
]


def _properties():
    return Model.get_schema()["properties"]


def test_form_labels_come_from_the_aliases():
    titles = {name: prop["title"] for name, prop in _properties().items()}

    assert {name: title.en for name, title in titles.items()} == LABELS
    for name, title in titles.items():
        assert all([title.es, title.pt, title.de, title.zh]), name


def test_schema_keeps_its_name():
    assert Model.SCHEMA.__name__ == "StableDiffusionControlNetCannySchema"


def test_removed_fields_are_gone():
    assert "model_name" not in _properties()
    assert "huggingface_key" not in _properties()


def test_fields_follow_the_shared_order():
    assert list(_properties()) == [
        "negative_prompt",
        "num_inference_steps",
        "guidance_scale",
        "controlnet_conditioning_scale",
        "num_images_per_prompt",
        "seed",
        "device",
        "gpu_memory_mode",
    ]


def test_placeholders_come_from_the_model_card():
    properties = _properties()

    for name, value in PLACEHOLDERS.items():
        assert properties[name]["placeholder"] == value


def test_negative_prompt_is_optional_with_an_empty_placeholder():
    branches = _properties()["negative_prompt"]["anyOf"]

    assert "negative_prompt" not in Model.get_schema()["required"]
    assert {"type": "null"} in branches
    assert [b["placeholder"] for b in branches if b.get("type") == "string"] == [""]


def test_placeholder_defaults_validate():
    validated = Model.SCHEMA.model_validate(schema_placeholder_defaults(Model))

    assert validated.negative_prompt is None
    assert validated.num_inference_steps == 50


@pytest.mark.parametrize(("name", "value"), AT_BOUNDS)
def test_values_at_each_bound_are_accepted(name, value):
    params = {**schema_placeholder_defaults(Model), name: value}

    assert getattr(Model.SCHEMA.model_validate(params), name) == value


@pytest.mark.parametrize(("name", "value"), OUT_OF_BOUNDS)
def test_values_past_each_bound_are_rejected(name, value):
    params = {**schema_placeholder_defaults(Model), name: value}

    with pytest.raises(ValidationError):
        Model.SCHEMA.model_validate(params)


def test_parameters_saved_by_the_previous_release_still_validate():
    saved = {
        "huggingface_key": "hf_old",
        "negative_prompt": "",
        "num_inference_steps": 15,
        "guidance_scale": 3.5,
        "device": DEVICE_PLACEHOLDER,
        "seed": -1,
        "num_images_per_prompt": 1,
        "controlnet_conditioning_scale": 1.0,
    }

    validated = Model.SCHEMA.model_validate(saved)

    assert validated.gpu_memory_mode == "auto"
    assert "huggingface_key" not in validated.model_dump()
