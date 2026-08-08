"""Build and smoke-test the YOLOv8s+SCALE model without training it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.scale_yolo import build_scale_yolo, transfer_yolov8_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-yaml", type=Path, default=ROOT / "model" / "yolov8s_scale.yaml")
    parser.add_argument("--base-weights", type=Path, default=ROOT / "weights" / "yolo8s.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-base-transfer", action="store_true")
    args = parser.parse_args()

    model = build_scale_yolo(args.model_yaml)
    classes_file = ROOT / "dataset" / "classes.txt"
    class_names = (
        [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if classes_file.is_file()
        else []
    )
    if class_names:
        model.model.names = {index: name for index, name in enumerate(class_names)}

    transfer_report = None
    if args.base_weights.is_file() and not args.skip_base_transfer:
        transfer_report = transfer_yolov8_weights(model, args.base_weights)

    model.model.eval()
    with torch.no_grad():
        output = model.model(torch.zeros(1, 3, args.imgsz, args.imgsz))
    params = sum(parameter.numel() for parameter in model.model.parameters())
    summary = {
        "model_yaml": str(args.model_yaml.resolve()),
        "input_shape": [1, 3, args.imgsz, args.imgsz],
        "output_type": type(output).__name__,
        "class_names": class_names,
        "parameters": params,
        "base_transfer": transfer_report,
        "trained": False,
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "model_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
