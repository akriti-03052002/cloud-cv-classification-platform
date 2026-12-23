
import pytest
from pathlib import Path
from PIL import Image
import yaml

from src.classification.validator import validate_classification_request

@pytest.fixture
def temp_image(tmp_path):
    image_path = tmp_path / "test_image.jpg"
    img = Image.new("RGB", (100, 100), color="blue")
    img.save(image_path)
    return image_path

@pytest.fixture
def corrupt_image(tmp_path):
    image_path = tmp_path / "corrupt_image.png"
    image_path.write_bytes(b"invalid_decoding_data_format")
    return image_path

def test_validation_successful_request(temp_image):
    # Validate clothing module on a valid image
    result = validate_classification_request("clothing", temp_image)
    
    assert isinstance(result, dict)
    assert "classes" in result
    assert "config_path" in result
    assert len(result["classes"]) == 6
    assert result["config_path"] == Path("configs/clothing_classes.yaml")

def test_validation_unsupported_module(temp_image):
    with pytest.raises(ValueError) as exc_info:
        validate_classification_request("invalid_module_name", temp_image)
    assert "Unsupported classification module" in str(exc_info.value)

def test_validation_missing_image():
    non_existent_path = Path("datasets/non_existent_image.jpg")
    with pytest.raises(FileNotFoundError) as exc_info:
        validate_classification_request("clothing", non_existent_path)
    assert "Image file not found" in str(exc_info.value)

def test_validation_corrupted_image(corrupt_image):
    with pytest.raises(IOError) as exc_info:
        validate_classification_request("clothing", corrupt_image)
    assert "Failed to open or decode image" in str(exc_info.value)

def test_validation_invalid_config_schema(temp_image, tmp_path, monkeypatch):
    # Temporarily point CONFIG_PATHS value to an invalid schema config
    invalid_config = tmp_path / "invalid_schema.yaml"
    invalid_config.write_text("invalid_key: no_classes_field")
    
    from src.classification import validator
    monkeypatch.setitem(validator.CONFIG_PATHS, "clothing", str(invalid_config))
    
    with pytest.raises(ValueError) as exc_info:
        validate_classification_request("clothing", temp_image)
    assert "Invalid configuration file" in str(exc_info.value)
