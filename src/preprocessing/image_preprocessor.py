
from pathlib import Path
import numpy as np
from PIL import Image

def preprocess_image(image_path, image_size=(224, 224)):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(image_size)

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    return image_array / 255.0


def preprocess_batch(image_paths, image_size=(224, 224)):

    processed_images = []

    for image_path in image_paths:
        processed_image = preprocess_image(
            image_path,
            image_size
        )

        processed_images.append(processed_image)

    if not processed_images:
        return np.empty(
            (0, image_size[1], image_size[0], 3),
            dtype=np.float32
        )

    return np.stack(processed_images, axis=0)
