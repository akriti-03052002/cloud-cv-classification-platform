
from pathlib import Path
from PIL import Image
import hashlib

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def compute_sha256(file_path):
    hasher = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_image(image_path):
    path = Path(image_path)

    result = {
        "file_path": str(path.resolve()),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "file_size_bytes": path.stat().st_size,
        "width": None,
        "height": None,
        "format": None,
        "sha256_hash": None,
        "status": "invalid",
        "error": None
    }

    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            result["width"] = image.width
            result["height"] = image.height
            result["format"] = image.format

        result["sha256_hash"] = compute_sha256(path)
        result["status"] = "valid"

    except Exception as error:
        result["error"] = str(error)

    return result


def inspect_dataset(dataset_dir, recursive=True):
    root = Path(dataset_dir)

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")

    paths = root.rglob("*") if recursive else root.iterdir()
    all_files = sorted(p for p in paths if p.is_file())

    image_files = [
        p for p in all_files
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    ignored_files = [
        str(p.resolve()) for p in all_files
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS
    ]

    results = [inspect_image(p) for p in image_files]

    valid = [x for x in results if x["status"] == "valid"]
    invalid = [x for x in results if x["status"] == "invalid"]

    hash_groups = {}
    for item in valid:
        hash_groups.setdefault(item["sha256_hash"], []).append(
            item["file_path"]
        )

    duplicates = [
        paths for paths in hash_groups.values() if len(paths) > 1
    ]

    return {
        "dataset_directory": str(root.resolve()),
        "total_files": len(all_files),
        "supported_images": len(image_files),
        "valid_images": len(valid),
        "invalid_images": len(invalid),
        "ignored_files": len(ignored_files),
        "duplicate_groups": len(duplicates),
        "duplicate_files": sum(len(g) - 1 for g in duplicates),
        "images": results,
        "ignored_file_paths": ignored_files,
        "duplicates": duplicates
    }
