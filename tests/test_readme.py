from pathlib import Path

import pytest

from DashAI.back.models.utils import DEVICE_PLACEHOLDER

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

README = Path(__file__).resolve().parents[1] / "README.md"
HEADER = "| Name | Type | Default | Allowed range or choices | Meaning |"
COMPONENTS = [canny.StableDiffusionControlNetCannyModel]


def _table_after(heading):
    text = README.read_text(encoding="utf-8")
    section = text[text.index(heading) :]
    lines = section.splitlines()
    start = lines.index(HEADER) + 2
    rows = {}
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0].strip("`")] = cells[1:4]
    return rows


def _expected(name, prop):
    branches = prop.get("anyOf", [prop])
    main = next(branch for branch in branches if branch.get("type") != "null")
    types = [branch["type"] for branch in branches]
    kind = " or ".join(types)
    placeholder = main.get("placeholder", prop.get("placeholder"))
    if name == "device":
        assert placeholder == DEVICE_PLACEHOLDER
        assert "CPU" in main["enum"]
        return [kind, "first detected GPU, else `CPU`", "`CPU` or a detected GPU"]
    default = f"`{placeholder}`" if placeholder != "" else '`""`'
    if "enum" in main:
        allowed = ", ".join(f"`{value}`" for value in main["enum"])
    elif "minimum" in main and "maximum" in main:
        allowed = f"{main['minimum']} to {main['maximum']}"
    elif main["type"] == "integer":
        allowed = "any integer"
    else:
        allowed = "any text"
    return [kind, default, allowed]


@pytest.mark.parametrize("component", COMPONENTS, ids=lambda c: c.__name__)
def test_parameter_table_matches_the_schema(component):
    rows = _table_after(f"(`{component.__name__}`)")
    properties = component.get_schema()["properties"]

    assert list(rows) == list(properties)
    for name, prop in properties.items():
        assert rows[name] == _expected(name, prop), name
