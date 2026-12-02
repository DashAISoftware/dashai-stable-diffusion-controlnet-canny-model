import importlib
from importlib.metadata import entry_points

from DashAI.back.credentials.huggingface_credential import HuggingFaceCredential
from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.controlnet_task import ControlNetTask

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

PACKAGE = "dashai_stable_diffusion_controlnet_canny_model"
VARIANTS = {
    "StableDiffusionControlNetCannyModel": canny.StableDiffusionControlNetCannyModel
}
BASE = "StableDiffusion35ControlNetGenerationModel"


def _plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith(f"{PACKAGE}.")
    ]


def test_entry_points_list_exactly_the_variants():
    assert {point.name for point in _plugin_entry_points()} == set(VARIANTS)


def test_each_entry_point_loads_its_class():
    for point in _plugin_entry_points():
        assert point.load() is VARIANTS[point.name]
        assert point.load().__name__ == point.name


def test_module_imports_against_the_installed_dashai():
    module = importlib.import_module(
        f"{PACKAGE}.stable_diffusion_controlnet_canny_model"
    )
    assert module.StableDiffusionControlNetCannyModel.get_schema()["properties"]


def test_dashai_discovers_the_plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.plugins.utils import get_available_plugins

    names = [plugin.__name__ for plugin in get_available_plugins()]

    for name in VARIANTS:
        assert names.count(name) == 1
    assert BASE not in names


def test_startup_lists_each_variant_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in VARIANTS:
        assert names.count(name) == 1
    assert BASE not in names


def test_registry_registers_the_variants(components_root):
    registry = ComponentRegistry(
        initial_components=[ControlNetTask, HuggingFaceCredential, *VARIANTS.values()]
    )

    for name in VARIANTS:
        component = registry[name]
        related = {item["name"] for item in registry.get_related_components(name)}
        assert component["type"] == "GenerativeModel"
        assert "ControlNetTask" in related
        assert component["metadata"]["requires_download"] is True
        assert component["required_credentials"] == ["HuggingFaceCredential"]
