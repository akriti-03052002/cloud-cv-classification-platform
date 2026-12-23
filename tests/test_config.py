
from pathlib import Path
import yaml

def test_project_config_exists():
    config_path = Path("configs/project_config.yaml")
    assert config_path.exists(), "Project config file is missing"

def test_project_config_values():
    config_path = Path("configs/project_config.yaml")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    assert config["project"]["name"] == "cloud-cv-classification-platform"
    assert config["project"]["version"] == "0.1.0"

def test_classification_modules_enabled():
    config_path = Path("configs/project_config.yaml")

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    modules = config["classification"]["modules"]

    assert modules["clothing"] is True
    assert modules["colour"] is True
    assert modules["posture"] is True
    assert modules["safety_equipment"] is True
