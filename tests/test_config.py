from pathlib import Path

import pytest

import magsep
from magsep import Status, load_config

VALID = 'value = 2.0\nunit = "s"\nstatus = "source"\nsource = "Datasheet"\n'


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "parameters.toml"
    path.write_text("[x]\n" + body, encoding="utf-8")
    return path


def test_version_is_exposed() -> None:
    assert magsep.__version__


def test_packaged_defaults_load() -> None:
    config = load_config()
    assert config["sampling_time"].value == 60.0
    assert config["sampling_time"].status is Status.DESIGN


def test_with_status_selects_by_status() -> None:
    config = load_config()
    assert config.with_status(Status.DESIGN) == ["sampling_time", "grade_requirement"]


def test_custom_file_loads(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID + "low = 1.0\nhigh = 3.0\n"))
    assert len(config) == 1
    assert (config["x"].low, config["x"].high) == (1.0, 3.0)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (VALID.replace('status = "source"\n', ""), "missing field 'status'"),
        (VALID.replace('unit = "s"\n', ""), "unit"),
        (VALID.replace("Datasheet", " "), "source must be a non-empty string"),
        (VALID.replace('"source"', '"guess"'), "guess"),
        (VALID.replace('"source"', '"assumption"'), "needs a range"),
        (VALID.replace("2.0", "nan"), "must be finite"),
        (VALID.replace("2.0", '"2.0"'), "must be a number"),
        (VALID + "low = 1.0\n", "given together"),
        (VALID + "low = 3.0\nhigh = 4.0\n", "outside"),
        (VALID + "typo = 1\n", "typo"),
    ],
)
def test_invalid_parameter_is_rejected(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        load_config(write(tmp_path, body))
    assert str(error.value).startswith("x: ")
