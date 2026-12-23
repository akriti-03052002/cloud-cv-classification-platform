
import pytest

from src.classification.config_loader import (
    load_classification_config
)


def test_load_clothing_config():
    config = load_classification_config(
        "configs/clothing_classes.yaml"
    )

    assert config["module"] == "clothing"
    assert "upper_body_clothing" in config["classes"]


def test_missing_config_raises_error():
    with pytest.raises(FileNotFoundError):
        load_classification_config(
            "configs/nonexistent.yaml"
        )


def test_invalid_config_raises_error(tmp_path):
    invalid_file = tmp_path / "invalid.yaml"
    invalid_file.write_text("invalid: true")

    with pytest.raises(ValueError):
        load_classification_config(invalid_file)
