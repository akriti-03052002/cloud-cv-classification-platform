
from pathlib import Path
import yaml
import pytest


CONFIG_FILES = {
    "clothing": "configs/clothing_classes.yaml",
    "colour": "configs/colour_classes.yaml",
    "posture": "configs/posture_classes.yaml",
    "safety_equipment": "configs/safety_equipment_classes.yaml",
}


@pytest.mark.parametrize(
    "module,config_path",
    CONFIG_FILES.items()
)
def test_classification_config_exists(module, config_path):
    assert Path(config_path).exists()


@pytest.mark.parametrize(
    "module,config_path",
    CONFIG_FILES.items()
)
def test_classification_config_is_valid(module, config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    assert config["module"] == module
    assert isinstance(config["classes"], list)
    assert len(config["classes"]) > 0
    assert len(config["classes"]) == len(set(config["classes"]))
