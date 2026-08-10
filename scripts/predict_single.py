"""Run object detection on one image with the trained SFCHD-SCALE model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = ROOT / "runs" / "yolov8s_scale_sfchd_first" / "weights" / "best.pt"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "predict_single"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to predict.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained .pt checkpoint.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda:0", help="Inference device, e.g. cuda:0 or cpu.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--label-scale", type=float, default=0.55, help="OpenCV label font scale.")
    parser.add_argument("--line-width", type=int, default=2, help="Bounding-box line width in pixels.")
    return parser


def _intersects(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return not (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


def _place_label(
    box: tuple[int, int, int, int],
    label_size: tuple[int, int],
    image_size: tuple[int, int],
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Find a visible label rectangle that does not overlap existing labels."""

    image_width, image_height = image_size
    label_width, label_height = label_size
    x1, y1, x2, y2 = box
    step = max(label_height + 6, 12)
    max_offset = image_width + image_height + step

    def clamp(left: int, top: int) -> tuple[int, int]:
        left = max(0, min(left, max(image_width - label_width, 0)))
        top = max(0, min(top, max(image_height - label_height, 0)))
        return left, top

    for offset in range(0, max_offset, step):
        candidates = (
            (x1 + offset, y1 - label_height - offset),
            (x1 - offset, y1 - label_height - offset),
            (x1 + offset, y2 + offset),
            (x1 - offset, y2 + offset),
            (x2 + offset, y1 - label_height),
            (x2 + offset, y2),
        )
        for left, top in candidates:
            left, top = clamp(left, top)
            rectangle = (left, top, left + label_width, top + label_height)
            if not any(_intersects(rectangle, other) for other in occupied):
                return rectangle

    left, top = clamp(x1, y1 - label_height)
    return left, top, left + label_width, top + label_height


def _render_clean_result(result: Any, label_scale: float, line_width: int):
    import cv2
    from ultralytics.utils.plotting import colors

    # Let Ultralytics draw only the boxes. Labels are rendered below with
    # collision-aware placement so overlapping detections remain readable.
    image = result.plot(labels=False, conf=False, line_width=line_width)
    image_height, image_width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    padding = 5
    occupied: list[tuple[int, int, int, int]] = []

    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        coordinates = [int(round(value)) for value in box.xyxy[0].tolist()]
        label = result.names.get(class_id, str(class_id)) if isinstance(result.names, dict) else result.names[class_id]
        text = f"{label} {confidence:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, font, label_scale, 1)
        label_size = (
            text_width + padding * 2,
            text_height + baseline + padding * 2,
        )
        detections.append((coordinates, text, label_size, colors(class_id, bgr=True)))

    # Place upper detections first, making the crowded areas easier to read.
    detections.sort(key=lambda item: (item[0][1], item[0][0]))
    for coordinates, text, label_size, color in detections:
        x1, y1, x2, y2 = coordinates
        box = (
            max(0, min(x1, image_width - 1)),
            max(0, min(y1, image_height - 1)),
            max(0, min(x2, image_width - 1)),
            max(0, min(y2, image_height - 1)),
        )
        left, top, right, bottom = _place_label(
            box,
            label_size,
            (image_width, image_height),
            occupied,
        )
        occupied.append((left, top, right, bottom))
        cv2.rectangle(image, (left, top), (right, bottom), color, thickness=-1)
        text_origin = (left + padding, top + padding + int(label_size[1] * 0.65))
        cv2.putText(image, text, text_origin, font, label_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return image


def main() -> None:
    args = build_parser().parse_args()
    image_path = args.image.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if args.imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {args.imgsz}.")
    if not 0 < args.conf <= 1:
        raise ValueError(f"conf must be in (0, 1], got {args.conf}.")
    if args.label_scale <= 0:
        raise ValueError(f"label-scale must be positive, got {args.label_scale}.")
    if args.line_width <= 0:
        raise ValueError(f"line-width must be positive, got {args.line_width}.")

    from model.scale_yolo import register_scale_module

    register_scale_module()
    from ultralytics import YOLO

    model = YOLO(str(model_path), task="detect")
    results = model.predict(
        source=str(image_path),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        verbose=False,
    )
    result = results[0]

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / image_path.name
    import cv2

    annotated_image = _render_clean_result(result, args.label_scale, args.line_width)
    if not cv2.imwrite(str(output_path), annotated_image):
        raise OSError(f"Failed to save prediction image: {output_path}")

    print(f"Model: {model_path}")
    print(f"Image: {image_path}")
    print(f"Saved: {output_path}")
    print(f"Detections: {len(result.boxes)}")
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        coordinates = [round(float(value), 1) for value in box.xyxy[0].tolist()]
        label = result.names.get(class_id, str(class_id)) if isinstance(result.names, dict) else result.names[class_id]
        print(f"  {label}: {confidence:.3f} {coordinates}")


if __name__ == "__main__":
    main()
