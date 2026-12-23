
import csv
import hashlib

import pytest

from pathlib import Path
from PIL import Image

from src.data.dataset_manager import DatasetManager


@pytest.fixture
def temp_dataset_env(tmp_path):
    base_dir = tmp_path / "datasets"
    raw_dir = base_dir / "raw"
    raw_dir.mkdir(parents=True)

    image_paths = []

    for i in range(10):
        image_path = raw_dir / f"image_{i}.png"

        image = Image.new(
            "RGB",
            (50, 50),
            color=(i * 10, 100, 150)
        )

        image.save(image_path)
        image_paths.append(image_path)

    return base_dir, image_paths


def read_records(manager):
    with manager.metadata_path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


def make_records(image_paths):
    return [
        {
            "file_path": str(path),
            "clothing": "upper_body_clothing",
            "colour": "blue",
            "posture": "standing",
            "safety_equipment": "helmet"
        }
        for path in image_paths
    ]


def test_dataset_manager_initialization(temp_dataset_env):
    base_dir, _ = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    assert manager.metadata_path.exists()

    records = read_records(manager)

    assert records == []
    assert manager.COLUMNS == [
        "file_path",
        "sha256_hash",
        "split",
        "clothing_label",
        "colour_label",
        "posture_label",
        "safety_equipment_label"
    ]


def test_register_images_and_duplicates(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    registered = manager.register_images(
        make_records(image_paths[:5])
    )

    assert registered == 5

    registered_again = manager.register_images([
        {"file_path": str(image_paths[0])}
    ])

    assert registered_again == 0

    assert len(read_records(manager)) == 5


def test_duplicate_detection_within_same_batch(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    records = [
        {"file_path": str(image_paths[0])},
        {"file_path": str(image_paths[0])},
        {"file_path": str(image_paths[1])}
    ]

    registered = manager.register_images(records)

    assert registered == 2
    assert len(read_records(manager)) == 2


def test_sha256_hash_is_correct(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images([
        {"file_path": str(image_paths[0])}
    ])

    record = read_records(manager)[0]

    expected_hash = hashlib.sha256(
        image_paths[0].read_bytes()
    ).hexdigest()

    assert record["sha256_hash"] == expected_hash


def test_invalid_label_is_rejected(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    with pytest.raises(ValueError, match="Invalid label"):
        manager.register_images([
            {
                "file_path": str(image_paths[0]),
                "clothing": "invalid_clothing_label"
            }
        ])

    assert len(read_records(manager)) == 0


def test_corrupted_image_is_rejected(temp_dataset_env):
    base_dir, _ = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    corrupted_path = base_dir / "raw" / "corrupted.png"
    corrupted_path.write_bytes(b"not a real image")

    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        manager.register_images([
            {"file_path": str(corrupted_path)}
        ])

    assert len(read_records(manager)) == 0


def test_partition_dataset(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images(make_records(image_paths))

    manager.partition_dataset(
        test_size=0.2,
        val_size=0.2,
        random_seed=42
    )

    stats = manager.get_statistics()

    assert stats["total_images"] == 10
    assert stats["splits"]["train"] == 6
    assert stats["splits"]["val"] == 2
    assert stats["splits"]["test"] == 2


def test_partition_is_reproducible(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images(make_records(image_paths))

    manager.partition_dataset(random_seed=42)

    first_assignment = {
        record["file_path"]: record["split"]
        for record in read_records(manager)
    }

    # Reset records to unassigned for a reproducibility check.
    records = read_records(manager)

    for record in records:
        record["split"] = "unassigned"

    manager._write_metadata(records)

    manager.partition_dataset(random_seed=42)

    second_assignment = {
        record["file_path"]: record["split"]
        for record in read_records(manager)
    }

    assert first_assignment == second_assignment


def test_existing_splits_are_preserved(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images([
        {
            "file_path": str(image_paths[0]),
            "split": "test"
        },
        {
            "file_path": str(image_paths[1]),
            "split": "train"
        },
        *make_records(image_paths[2:])
    ])

    manager.partition_dataset(random_seed=42)

    records = read_records(manager)

    assert records[0]["split"] == "test"
    assert records[1]["split"] == "train"

    assert all(
        record["split"] in {"train", "val", "test"}
        for record in records
    )


def test_invalid_split_ratios(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images(make_records(image_paths))

    with pytest.raises(ValueError):
        manager.partition_dataset(
            test_size=0.8,
            val_size=0.3
        )

    with pytest.raises(ValueError):
        manager.partition_dataset(
            test_size=0,
            val_size=0.2
        )


def test_dataset_statistics(temp_dataset_env):
    base_dir, image_paths = temp_dataset_env

    manager = DatasetManager(base_dir=base_dir)

    manager.register_images(make_records(image_paths))

    stats = manager.get_statistics()

    assert stats["total_images"] == 10

    assert stats["label_distribution"]["clothing"] == {
        "upper_body_clothing": 10
    }

    assert stats["label_distribution"]["colour"] == {
        "blue": 10
    }
