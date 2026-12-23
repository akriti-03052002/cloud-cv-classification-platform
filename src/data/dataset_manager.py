
import csv
import hashlib
import random
import os

from pathlib import Path
from PIL import Image

from src.classification.validator import (
    SUPPORTED_MODULES,
    CONFIG_PATHS
)
from src.classification.config_loader import load_classification_config


class DatasetManager:
    """Manage image metadata, duplicate detection and dataset splits."""

    COLUMNS = [
        "file_path",
        "sha256_hash",
        "split",
        "clothing_label",
        "colour_label",
        "posture_label",
        "safety_equipment_label"
    ]

    SPLITS = {"unassigned", "train", "val", "test"}

    def __init__(
        self,
        base_dir="datasets",
        metadata_filename="metadata/image_metadata.csv"
    ):
        self.base_dir = Path(base_dir)
        self.metadata_path = self.base_dir / metadata_filename

        self.metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.class_options = {}

        for module in SUPPORTED_MODULES:
            config = load_classification_config(
                Path(CONFIG_PATHS[module])
            )
            self.class_options[module] = set(config["classes"])

        self._init_metadata()

    def _init_metadata(self):
        if not self.metadata_path.exists():
            self._write_metadata([])

        else:
            with self.metadata_path.open(
                "r",
                newline="",
                encoding="utf-8"
            ) as file:
                reader = csv.DictReader(file)
                existing_columns = reader.fieldnames

            if existing_columns != self.COLUMNS:
                raise ValueError(
                    "Existing metadata CSV has an unexpected schema. "
                    "Please inspect it before making changes."
                )

    def _read_metadata(self):
        with self.metadata_path.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:
            return list(csv.DictReader(file))

    def _write_metadata(self, records):
        """Write metadata atomically to avoid partial CSV files."""

        temporary_path = self.metadata_path.with_name(
            self.metadata_path.name + ".tmp"
        )

        try:
            with temporary_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=self.COLUMNS
                )
                writer.writeheader()
                writer.writerows(records)

            os.replace(temporary_path, self.metadata_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def compute_sha256(self, file_path):
        hasher = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(
                lambda: file.read(8192),
                b""
            ):
                hasher.update(chunk)

        return hasher.hexdigest()

    def _validate_image(self, path):
        if not path.exists():
            raise FileNotFoundError(
                f"Image not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"Path is not a file: {path}"
            )

        try:
            with Image.open(path) as image:
                image.verify()

        except Exception as error:
            raise ValueError(
                f"Invalid or corrupted image: {path}"
            ) from error

    def _validate_label(self, module, label):
        if label in (None, ""):
            return ""

        if label not in self.class_options[module]:
            raise ValueError(
                f"Invalid label '{label}' for module '{module}'. "
                f"Allowed labels: {sorted(self.class_options[module])}"
            )

        return label

    def register_images(self, image_records):
        """
        Register image metadata.

        Each record requires file_path.
        Optional labels: clothing, colour, posture, safety_equipment.
        """

        existing_records = self._read_metadata()

        known_hashes = {
            record["sha256_hash"]
            for record in existing_records
        }

        new_records = []

        for record in image_records:
            if "file_path" not in record:
                raise ValueError(
                    "Every image record must contain file_path."
                )

            path = Path(record["file_path"]).expanduser().resolve()

            self._validate_image(path)

            image_hash = self.compute_sha256(path)

            if image_hash in known_hashes:
                continue

            labels = {}

            for module in SUPPORTED_MODULES:
                labels[f"{module}_label"] = self._validate_label(
                    module,
                    record.get(module)
                )

            split = record.get("split", "unassigned")

            if split not in self.SPLITS:
                raise ValueError(
                    f"Invalid split '{split}'. "
                    f"Allowed values: {sorted(self.SPLITS)}"
                )

            new_records.append({
                "file_path": str(path),
                "sha256_hash": image_hash,
                "split": split,
                **labels
            })

            # Also prevents duplicates within this registration batch.
            known_hashes.add(image_hash)

        if new_records:
            updated_records = existing_records + new_records
            self._write_metadata(updated_records)

        return len(new_records)

    def partition_dataset(
        self,
        test_size=0.2,
        val_size=0.1,
        random_seed=42
    ):
        """
        Randomly partition only unassigned records.

        Existing train/val/test assignments are preserved.
        This method does not guarantee class-stratified splits.
        """

        if not (
            isinstance(test_size, (int, float))
            and isinstance(val_size, (int, float))
        ):
            raise TypeError("Split ratios must be numeric.")

        if test_size <= 0 or val_size <= 0:
            raise ValueError(
                "test_size and val_size must both be greater than zero."
            )

        if test_size + val_size >= 1:
            raise ValueError(
                "test_size + val_size must be less than 1."
            )

        records = self._read_metadata()

        unassigned_indices = [
            index
            for index, record in enumerate(records)
            if record["split"] == "unassigned"
        ]

        count = len(unassigned_indices)

        if count == 0:
            return

        if count < 3:
            raise ValueError(
                "At least 3 unassigned images are required for "
                "train/validation/test splitting."
            )

        indices = unassigned_indices.copy()
        random.Random(random_seed).shuffle(indices)

        temporary_count = round(
            count * (test_size + val_size)
        )

        temporary_count = max(
            2,
            min(temporary_count, count - 1)
        )

        validation_count = round(
            temporary_count * val_size / (test_size + val_size)
        )

        validation_count = max(
            1,
            min(validation_count, temporary_count - 1)
        )

        test_count = temporary_count - validation_count

        train_indices = indices[temporary_count:]
        val_indices = indices[:validation_count]
        test_indices = indices[
            validation_count:temporary_count
        ]

        if not train_indices or not val_indices or not test_indices:
            raise ValueError(
                "Not enough images to create all three non-empty splits."
            )

        for index in train_indices:
            records[index]["split"] = "train"

        for index in val_indices:
            records[index]["split"] = "val"

        for index in test_indices:
            records[index]["split"] = "test"

        self._write_metadata(records)

    def get_statistics(self):
        records = self._read_metadata()

        statistics = {
            "total_images": len(records),
            "splits": {},
            "label_distribution": {}
        }

        for record in records:
            split = record["split"]
            statistics["splits"][split] = (
                statistics["splits"].get(split, 0) + 1
            )

        for module in SUPPORTED_MODULES:
            column = f"{module}_label"
            distribution = {}

            for record in records:
                label = record[column]

                if label:
                    distribution[label] = (
                        distribution.get(label, 0) + 1
                    )

            statistics["label_distribution"][module] = distribution

        return statistics
