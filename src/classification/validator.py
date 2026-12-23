
import os
from pathlib import Path
from PIL import Image
import yaml

from src.classification.config_loader import load_classification_config

SUPPORTED_MODULES = {"clothing", "colour", "posture", "safety_equipment"}
CONFIG_PATHS = {
    "clothing": "configs/clothing_classes.yaml",
    "colour": "configs/colour_classes.yaml",
    "posture": "configs/posture_classes.yaml",
    "safety_equipment": "configs/safety_equipment_classes.yaml"
}

def validate_classification_request(module_name, image_path):
    """
    Validates a classification request including module support, input image integrity, 
    and the availability of the associated YAML configurations.
    
    Args:
        module_name (str): Name of the target classification module.
        image_path (str or Path): Path to the target image file.
        
    Returns:
        dict: A dictionary containing loaded configuration detail such as:
              {'classes': list, 'config_path': Path}
              
    Raises:
        ValueError: If the module is unsupported or config file structure is invalid.
        FileNotFoundError: If the image or configuration file is missing.
        IOError: If the image cannot be opened or is corrupted.
    """
    # 1. Validate Module Support
    if module_name not in SUPPORTED_MODULES:
        raise ValueError(f"Unsupported classification module: '{module_name}'. Supported modules: {list(SUPPORTED_MODULES)}")

    # 2. Validate Image Path and Existence
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found at path: {img_path}")
    
    if not img_path.is_file():
        raise ValueError(f"Provided path is not a file: {img_path}")

    # 3. Validate Image Decoding and Integrity
    try:
        with Image.open(img_path) as img:
            img.verify()
    except Exception as e:
        raise IOError(f"Failed to open or decode image at {img_path}. Error: {str(e)}")

    # 4. Validate Module Configuration File Availability & Loading
    config_path = Path(CONFIG_PATHS[module_name])
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file missing for module '{module_name}' at: {config_path}")

    try:
        config = load_classification_config(config_path)
    except Exception as e:
        raise ValueError(f"Invalid configuration file for module '{module_name}': {str(e)}")

    return {
        "classes": config["classes"],
        "config_path": config_path
    }
