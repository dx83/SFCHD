"""Train the YOLOv8s+SCALE model on XPU, CUDA, or CPU.

The default mode only builds the model and prints the planned configuration.
Training requires the explicit ``--run`` flag. With ``--device auto`` the
script prefers Intel XPU, then CUDA, and finally CPU.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-yaml", type=Path, default=ROOT / "model" / "yolov8s_scale.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    parser.add_argument("--base-weights", type=Path, default=ROOT / "weights" / "yolo8s.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, cuda[:index], or xpu[:index]. Auto prefers XPU, then CUDA, then CPU.",
    )
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default="yolov8s_scale_sfchd_acc")
    parser.add_argument("--run", action="store_true", help="Actually start training")
    parser.add_argument(
        "--allow-duplicate-openmp",
        action="store_true",
        help="Set KMP_DUPLICATE_LIB_OK=TRUE before importing PyTorch (unsafe workaround).",
    )
    return parser


def _backend_available(torch_module: Any, backend_name: str) -> bool:
    backend = getattr(torch_module, backend_name, None)
    if backend is None or not hasattr(backend, "is_available"):
        return False
    return bool(backend.is_available())


def _normalize_backend_device(requested: str) -> str:
    value = requested.strip().lower()
    if value == "cuda":
        return "cuda:0"
    if value == "xpu":
        return "xpu:0"
    if value.isdigit():
        return f"cuda:{value}"
    return value


def _validate_backend_device(torch_module: Any, device: str, backend_name: str) -> str:
    if not _backend_available(torch_module, backend_name):
        raise RuntimeError(
            f"Requested {backend_name.upper()} device '{device}', but the {backend_name.upper()} "
            "backend is unavailable in this Python environment. Install a compatible PyTorch build "
            f"and verify torch.{backend_name}.is_available()."
        )

    backend = getattr(torch_module, backend_name)
    suffix = device[len(backend_name) :].lstrip(":")
    indices = [0] if not suffix else [int(item) for item in suffix.split(",") if item.isdigit()]
    if not indices or len(indices) != len(suffix.split(",")):
        raise ValueError(
            f"Invalid {backend_name.upper()} device '{device}'. Use '{backend_name}', "
            f"'{backend_name}:0', or '{backend_name}:0,1'."
        )

    count = int(backend.device_count())
    if any(index < 0 or index >= count for index in indices):
        raise RuntimeError(
            f"Requested {backend_name.upper()} device '{device}', but only {count} "
            f"{backend_name.upper()} device(s) are available."
        )
    return device


def resolve_device(requested: str, torch_module: Any) -> str:
    """Resolve and validate a user device specification for Ultralytics."""

    value = requested.strip().lower()
    if value == "auto":
        if _backend_available(torch_module, "xpu"):
            return _validate_backend_device(torch_module, "xpu:0", "xpu")
        if _backend_available(torch_module, "cuda"):
            return _validate_backend_device(torch_module, "cuda:0", "cuda")
        return "cpu"

    device = _normalize_backend_device(value)
    if device == "cpu":
        return device
    if device.startswith("xpu"):
        return _validate_backend_device(torch_module, device, "xpu")
    if device.startswith("cuda"):
        return _validate_backend_device(torch_module, device, "cuda")
    raise ValueError(
        f"Unsupported device '{requested}'. Use auto, cpu, cuda[:index], or xpu[:index]."
    )


def main() -> None:
    args = build_parser().parse_args()

    # This must happen before importing torch. It is intentionally opt-in
    # because KMP_DUPLICATE_LIB_OK is an unsafe workaround for mixed OpenMP
    # runtimes and can cause crashes or silent numerical issues.
    if args.allow_duplicate_openmp:
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    import torch

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    from model.scale_yolo import build_scale_yolo, transfer_yolov8_weights

    device = resolve_device(args.device, torch)
    model = build_scale_yolo(args.model_yaml)
    if args.base_weights.is_file():
        report = transfer_yolov8_weights(model, args.base_weights)
        print(f"Transferred base weights: {report}")

    config = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "project": str(args.project.resolve()),
        "name": args.name,
    }
    print(f"Requested device: {args.device}")
    print(f"Resolved device: {device}")
    print("Training configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    if not args.run:
        print("Dry-run complete. Add --run to start training.")
        return

    model.train(**config)


if __name__ == "__main__":
    main()
