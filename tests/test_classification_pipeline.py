
import pytest
from pathlib import Path
from PIL import Image

from src.classification.pipeline import run_classification_pipeline

@pytest.fixture
def temp_valid_image(tmp_path):
    image_path = tmp_path / "valid_sample.png"
    img = Image.new("RGB", (300, 300), color="green")
    img.save(image_path)
    return image_path

@pytest.fixture
def temp_corrupt_image(tmp_path):
    image_path = tmp_path / "corrupt_sample.png"
    image_path.write_bytes(b"not_an_image_format_data_corrupt")
    return image_path

def test_pipeline_successful_stub_execution(temp_valid_image):
    # Execute pipeline on a supported module with a valid image
    result = run_classification_pipeline("clothing", temp_valid_image)

    # Verify output structure adhering to output schema & standard developmental stub return
    assert isinstance(result, dict)
    assert result["module"] == "clothing"
    assert result["prediction"] is None
    assert result["confidence"] == 0.0
    assert "stub_not_implemented" in result["status"]

def test_pipeline_unsupported_module(temp_valid_image):
    # Ensure pipeline raises ValueError for invalid modules
    with pytest.raises(ValueError) as exc_info:
        run_classification_pipeline("invalid_module", temp_valid_image)
    assert "Unsupported classification module" in str(exc_info.value)

def test_pipeline_missing_image():
    # Ensure pipeline raises FileNotFoundError for missing images
    with pytest.raises(FileNotFoundError) as exc_info:
        run_classification_pipeline("colour", "datasets/non_existent_img.jpg")
    assert "Image file not found" in str(exc_info.value)

def test_pipeline_corrupted_image(temp_corrupt_image):
    # Ensure pipeline raises IOError for corrupted images during validation stage
    with pytest.raises(IOError) as exc_info:
        run_classification_pipeline("posture", temp_corrupt_image)
    assert "Failed to open or decode image" in str(exc_info.value)
