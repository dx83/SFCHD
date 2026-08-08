"""Future training entry point for the YOLOv8s+SCALE model.

The default mode only builds the model and prints the planned configuration.
Training requires the explicit ``--run`` flag.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.scale_yolo import build_scale_yolo, transfer_yolov8_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-yaml", type=Path, default=ROOT / "model" / "yolov8s_scale.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    parser.add_argument("--base-weights", type=Path, default=ROOT / "weights" / "yolo8s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="yolov8s_scale_sfchd")
    parser.add_argument("--run", action="store_true", help="Actually start training")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    model = build_scale_yolo(args.model_yaml)
    if args.base_weights.is_file():
        report = transfer_yolov8_weights(model, args.base_weights)
        print(f"Transferred base weights: {report}")

    config = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": str(args.project.resolve()),
        "name": args.name,
    }
    print("Training configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    if not args.run:
        print("Dry-run complete. Add --run to start training.")
        return

    model.train(**config)


if __name__ == "__main__":
    main()
