
from pathlib import Path
import yaml


def load_classification_config(config_path):

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML dictionary")

    if "module" not in config or "classes" not in config:
        raise ValueError("Configuration must contain module and classes")

    if not isinstance(config["classes"], list) or not config["classes"]:
        raise ValueError("Classes must be a non-empty list")

    return config
