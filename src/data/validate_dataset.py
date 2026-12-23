
from pathlib import Path
from PIL import Image

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}

def validate_dataset(dataset_dir):
    dataset_path = Path(dataset_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_path}"
        )

    results = []

    for image_path in dataset_path.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in SUPPORTED_FORMATS:
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()

            results.append({
                "file": str(image_path),
                "status": "valid",
                "error": None
            })

        except Exception as error:
            results.append({
                "file": str(image_path),
                "status": "invalid",
                "error": str(error)
            })

    valid_count = sum(
        item["status"] == "valid" for item in results
    )

    invalid_count = sum(
        item["status"] == "invalid" for item in results
    )

    return {
        "total_images": len(results),
        "valid_images": valid_count,
        "invalid_images": invalid_count,
        "details": results
    }
