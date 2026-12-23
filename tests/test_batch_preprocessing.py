
import numpy as np
from PIL import Image

from src.preprocessing.image_preprocessor import preprocess_batch


def test_batch_output_shape(tmp_path):
    image_paths = []

    for i in range(3):
        image_path = tmp_path / f"image_{i}.png"
        Image.new("RGB", (100, 100), color="red").save(image_path)
        image_paths.append(image_path)

    batch = preprocess_batch(image_paths)

    assert batch.shape == (3, 224, 224, 3)


def test_batch_output_dtype_and_range(tmp_path):
    image_path = tmp_path / "image.png"
    Image.new("RGB", (100, 100), color="blue").save(image_path)

    batch = preprocess_batch([image_path])

    assert batch.dtype == np.float32
    assert batch.min() >= 0.0
    assert batch.max() <= 1.0


def test_empty_batch():
    batch = preprocess_batch([])

    assert batch.shape == (0, 224, 224, 3)
    assert batch.dtype == np.float32
