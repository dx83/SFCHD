"""Validate the prepared SFCHD YOLO dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate_split(dataset_root: Path, split: str, class_count: int) -> tuple[int, int]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No JPG images found in {image_dir}")
    instances = 0
    errors = []
    for image in images:
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            errors.append(f"missing label: {label.name}")
            continue
        for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                errors.append(f"{label.name}:{line_number}: expected 5 fields")
                continue
            try:
                class_id = int(fields[0])
                values = [float(value) for value in fields[1:]]
            except ValueError:
                errors.append(f"{label.name}:{line_number}: non-numeric label")
                continue
            if not 0 <= class_id < class_count:
                errors.append(f"{label.name}:{line_number}: invalid class {class_id}")
            if any(not 0.0 <= value <= 1.0 for value in values) or values[2] <= 0 or values[3] <= 0:
                errors.append(f"{label.name}:{line_number}: invalid normalized box")
            instances += 1
    if errors:
        preview = "\n".join(errors[:20])
        raise ValueError(f"{split}: {len(errors)} validation errors\n{preview}")
    return len(images), instances


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=root / "dataset")
    args = parser.parse_args()

    classes = [
        line.strip()
        for line in (args.dataset_root / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_names = {path.name for path in (args.dataset_root / "images" / "train").glob("*.jpg")}
    val_names = {path.name for path in (args.dataset_root / "images" / "val").glob("*.jpg")}
    if train_names & val_names:
        raise ValueError("Train/val image overlap detected")

    train_images, train_instances = validate_split(args.dataset_root, "train", len(classes))
    val_images, val_instances = validate_split(args.dataset_root, "val", len(classes))
    report = {
        "classes": classes,
        "train": {"images": train_images, "instances": train_instances},
        "val": {"images": val_images, "instances": val_instances},
        "total_images": train_images + val_images,
        "total_instances": train_instances + val_instances,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
