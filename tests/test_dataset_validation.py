
from pathlib import Path
from PIL import Image

from src.data.validate_dataset import validate_dataset


def test_valid_image(tmp_path):
    image_path = tmp_path / "valid.jpg"
    Image.new("RGB", (100, 100), color="red").save(image_path)

    result = validate_dataset(tmp_path)

    assert result["total_images"] == 1
    assert result["valid_images"] == 1
    assert result["invalid_images"] == 0


def test_corrupted_image(tmp_path):
    image_path = tmp_path / "corrupted.jpg"
    image_path.write_bytes(b"this is not a valid image")

    result = validate_dataset(tmp_path)

    assert result["total_images"] == 1
    assert result["valid_images"] == 0
    assert result["invalid_images"] == 1


def test_empty_dataset(tmp_path):
    result = validate_dataset(tmp_path)

    assert result["total_images"] == 0
    assert result["valid_images"] == 0
    assert result["invalid_images"] == 0
