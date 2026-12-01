from pathlib import Path

import pytest

from DashAI.back.models.utils import DEVICE_PLACEHOLDER

from dashai_stable_diffusion_controlnet_canny_model import (
    stable_diffusion_controlnet_canny_model as canny,
)

README = Path(__file__).resolve().parents[1] / "README.md"
COMPONENTS = [canny.StableDiffusionControlNetCannyModel]
TYPES = {"integer": "integer", "number": "float", "string": "string"}


def section(title):
    text = README.read_text(encoding="utf-8")
    return text.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def parameter_rows():
    rows = {}
    for line in section("Parameters").splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0].strip("`")] = cells[1:]
    return rows


def number(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def expected_row(name, prop):
    if "anyOf" in prop:
        branch = next(b for b in prop["anyOf"] if b.get("type") != "null")
        description = branch["description"].en
        placeholder = branch["placeholder"]
        kind = f"{TYPES[branch['type']]}, optional"
        allowed = "any text"
        default = "empty" if placeholder == "" else str(placeholder)
        return [kind, default, allowed], description
    description = prop["description"].en
    if "enum" in prop:
        if name == "device":
            assert prop["placeholder"] == DEVICE_PLACEHOLDER
            assert "CPU" in prop["enum"]
            return [
                "choice",
                "first detected GPU, else CPU",
                "`CPU` or a detected GPU",
            ], description
        allowed = ", ".join(f"`{value}`" for value in prop["enum"])
        return ["choice", f"`{prop['placeholder']}`", allowed], description
    if "minimum" in prop:
        allowed = f"{number(prop['minimum'])} to {number(prop['maximum'])}"
        if "multipleOf" in prop:
            allowed += f", multiple of {prop['multipleOf']}"
    else:
        allowed = f"any {TYPES[prop['type']]}"
    return [TYPES[prop["type"]], number(prop["placeholder"]), allowed], description


@pytest.mark.parametrize("cls", COMPONENTS)
def test_parameter_table_lists_the_schema_fields_in_order(cls):
    assert list(parameter_rows()) == list(cls.get_schema()["properties"])


@pytest.mark.parametrize("cls", COMPONENTS)
def test_parameter_table_matches_the_schema(cls):
    rows = parameter_rows()
    for name, prop in cls.get_schema()["properties"].items():
        cells, description = expected_row(name, prop)
        assert rows[name][:3] == cells, name
        assert description.startswith(rows[name][3]), name


@pytest.mark.parametrize("cls", COMPONENTS)
def test_parameter_section_names_every_component(cls):
    assert f"`{cls.__name__}`" in section("Parameters")


def test_references_come_right_before_the_license():
    text = README.read_text(encoding="utf-8")
    titles = [line for line in text.splitlines() if line.startswith("## ")]
    assert titles[-2:] == ["## References", "## License"]
