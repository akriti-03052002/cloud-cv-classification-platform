
from src.data.dataset_quality import (
    check_image_quality,
    evaluate_dataset_quality
)


def test_valid_image_passes_quality_check():
    image = {
        "file_path": "sample.jpg",
        "status": "valid",
        "width": 400,
        "height": 300,
        "file_size_bytes": 5000
    }
    result = check_image_quality(image)
    assert result["quality_status"] == "passed"
    assert result["warnings"] == []


def test_low_height_image_requires_review():
    image = {
        "file_path": "small.jpg",
        "status": "valid",
        "width": 300,
        "height": 200,
        "file_size_bytes": 2000
    }
    result = check_image_quality(image)
    assert result["quality_status"] == "review_required"
    assert "low_height" in result["warnings"]


def test_small_file_requires_review():
    image = {
        "file_path": "tiny.png",
        "status": "valid",
        "width": 300,
        "height": 300,
        "file_size_bytes": 500
    }
    result = check_image_quality(image)
    assert "small_file_size" in result["warnings"]


def test_invalid_image_is_flagged():
    image = {
        "file_path": "broken.jpg",
        "status": "invalid",
        "width": None,
        "height": None,
        "file_size_bytes": 0
    }
    result = check_image_quality(image)
    assert result["quality_status"] == "invalid"
    assert "invalid_image" in result["warnings"]


def test_dataset_quality_summary():
    inspection = {
        "images": [
            {
                "file_path": "good.jpg",
                "status": "valid",
                "width": 400,
                "height": 300,
                "file_size_bytes": 5000
            },
            {
                "file_path": "small.jpg",
                "status": "valid",
                "width": 300,
                "height": 200,
                "file_size_bytes": 2000
            },
            {
                "file_path": "broken.jpg",
                "status": "invalid",
                "width": None,
                "height": None,
                "file_size_bytes": 0
            }
        ]
    }
    result = evaluate_dataset_quality(inspection)
    assert result["total_images"] == 3
    assert result["passed"] == 1
    assert result["review_required"] == 1
    assert result["invalid"] == 1
