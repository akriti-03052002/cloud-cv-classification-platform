
def check_image_quality(
    image_info,
    min_width=224,
    min_height=224,
    min_file_size_bytes=1024
):
    warnings = []

    if image_info["status"] != "valid":
        return {
            "file_path": image_info["file_path"],
            "quality_status": "invalid",
            "warnings": ["invalid_image"]
        }

    if image_info["width"] < min_width:
        warnings.append("low_width")

    if image_info["height"] < min_height:
        warnings.append("low_height")

    if image_info["file_size_bytes"] < min_file_size_bytes:
        warnings.append("small_file_size")

    return {
        "file_path": image_info["file_path"],
        "quality_status": (
            "review_required" if warnings else "passed"
        ),
        "warnings": warnings
    }


def evaluate_dataset_quality(
    inspection_report,
    min_width=224,
    min_height=224,
    min_file_size_bytes=1024
):
    results = [
        check_image_quality(
            image,
            min_width,
            min_height,
            min_file_size_bytes
        )
        for image in inspection_report["images"]
    ]

    return {
        "total_images": len(results),
        "passed": sum(
            x["quality_status"] == "passed" for x in results
        ),
        "review_required": sum(
            x["quality_status"] == "review_required" for x in results
        ),
        "invalid": sum(
            x["quality_status"] == "invalid" for x in results
        ),
        "results": results
    }
