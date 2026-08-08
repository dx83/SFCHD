"""Copy SFCHD into a standard Windows-friendly YOLO dataset layout."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


EXPECTED_CLASSES = [
    "person",
    "helmet",
    "self_clothes",
    "safety_clothes",
    "head",
    "blur_head",
    "blur_clothes",
]


def read_split(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            names.append(Path(line).name)
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate image names found in {path}")
    return names


def copy_split(source_root: Path, output_root: Path, split: str, names: list[str]) -> int:
    image_source = source_root / "images"
    label_source = source_root / "labels"
    image_target = output_root / "dataset" / "images" / split
    label_target = output_root / "dataset" / "labels" / split
    missing = []

    for name in names:
        image_path = image_source / name
        label_path = label_source / f"{Path(name).stem}.txt"
        if not image_path.is_file() or not label_path.is_file():
            missing.append((name, not image_path.is_file(), not label_path.is_file()))
            continue
        shutil.copy2(image_path, image_target / name)
        shutil.copy2(label_path, label_target / label_path.name)

    if missing:
        preview = ", ".join(item[0] for item in missing[:10])
        raise FileNotFoundError(f"Missing source files for {len(missing)} items: {preview}")
    return len(names)


def write_yaml(dataset_root: Path, classes: list[str]) -> None:
    lines = ["path: .", "train: images/train", "val: images/val", "", "names:"]
    lines.extend(f"  {index}: {name}" for index, name in enumerate(classes))
    (dataset_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare(source_root: Path, output_root: Path) -> dict:
    classes_path = source_root / "classes.txt"
    classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected classes: {classes!r}; expected {EXPECTED_CLASSES!r}")

    split_root = source_root / "new_split_yolo"
    train_names = read_split(split_root / "train.txt")
    val_names = read_split(split_root / "val.txt")
    overlap = sorted(set(train_names) & set(val_names))
    if overlap:
        raise ValueError(f"Train/val overlap detected: {overlap[:10]}")

    output_dataset = output_root / "dataset"
    (output_dataset / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dataset / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dataset / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dataset / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (output_dataset / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    train_count = copy_split(source_root, output_root, "train", train_names)
    val_count = copy_split(source_root, output_root, "val", val_names)
    write_yaml(output_dataset, classes)

    manifest = {
        "source_root": str(source_root.resolve()),
        "output_root": str(output_root.resolve()),
        "split_source": str(split_root.resolve()),
        "classes": classes,
        "counts": {"train": train_count, "val": val_count, "total": train_count + val_count},
        "notes": [
            "Split membership is taken from new_split_yolo/train.txt and val.txt by basename.",
            "Stale Linux absolute paths, caches, and inconsistent COCO JSON entries are not copied.",
        ],
    }
    artifacts = output_root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(r"C:\Workspace\deeplearning\SH17\SFCHD_QY_final_dataset"),
    )
    parser.add_argument("--output-root", type=Path, default=root)
    args = parser.parse_args()
    manifest = prepare(args.source_root.resolve(), args.output_root.resolve())
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
