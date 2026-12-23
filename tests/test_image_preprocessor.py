
import numpy as np
from PIL import Image

from src.preprocessing.image_preprocessor import preprocess_image


def test_image_output_size(tmp_path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (400, 300), color="blue").save(image_path)

    result = preprocess_image(image_path)

    assert result.shape == (224, 224, 3)


def test_image_rgb_conversion(tmp_path):
    image_path = tmp_path / "sample_gray.png"
    Image.new("L", (100, 100), color=128).save(image_path)

    result = preprocess_image(image_path)

    assert result.shape[2] == 3


def test_image_normalization(tmp_path):
    image_path = tmp_path / "sample.jpg"
    Image.new("RGB", (100, 100), color="white").save(image_path)

    result = preprocess_image(image_path)

    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
