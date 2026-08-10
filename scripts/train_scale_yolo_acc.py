"""Train the YOLOv8s+SCALE model on XPU, CUDA, or CPU.

The script supports three mutually exclusive initialization modes:

* fresh training from the optional ``--base-weights`` checkpoint;
* weights-only fine-tuning from ``--weights``;
* full-state resume/extension from ``--resume``.

The default mode only builds the model and prints the planned configuration.
Training requires the explicit ``--run`` flag. With ``--device auto`` the
script prefers Intel XPU, then CUDA, and finally CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESUME_SCHEMA_VERSION = 1
DEFAULT_BASE_WEIGHTS = ROOT / "weights" / "yolo8s.pt"
DEFAULT_RUN_NAME = "yolov8s_scale_sfchd_acc"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-yaml", type=Path, default=ROOT / "model" / "yolov8s_scale.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    parser.add_argument(
        "--base-weights",
        type=Path,
        default=None,
        help="Base YOLOv8s weights for fresh compatible-layer initialization only.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume or extend from a full-state last.pt checkpoint.",
    )
    mode_group.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Load custom SCALE model weights only and start a new training run.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Total target epochs, including resumed epochs.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate override.")
    parser.add_argument(
        "--freeze",
        type=int,
        default=None,
        help="Freeze the first N model layers for fresh training or weights-only fine-tuning.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, cuda[:index], or xpu[:index]. Auto prefers XPU, then CUDA, then CPU.",
    )
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--run", action="store_true", help="Actually start training")
    parser.add_argument(
        "--allow-duplicate-openmp",
        action="store_true",
        help="Set KMP_DUPLICATE_LIB_OK=TRUE before importing PyTorch (unsafe workaround).",
    )
    return parser


def _canonicalize(value: Any) -> Any:
    """Convert YAML/checkpoint values into JSON-stable primitive values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _canonicalize(value.item())
        except (TypeError, ValueError):
            pass
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _digest(value: Any) -> str:
    serialized = json.dumps(
        _canonicalize(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_config_for_signature(config: dict[str, Any]) -> dict[str, Any]:
    """Remove Ultralytics-generated YAML fields before comparing architectures."""

    normalized = deepcopy(config)
    for key in ("yaml_file", "channels", "scale"):
        normalized.pop(key, None)
    return normalized


def _load_yaml(path: Path) -> dict[str, Any]:
    from ultralytics.utils import YAML

    loaded = YAML.load(str(path))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(loaded).__name__}.")
    return loaded


def _load_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only argument.
        checkpoint = torch.load(str(path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint {path} is not a dictionary checkpoint.")
    return checkpoint


def _normalize_names(names: Any) -> list[str]:
    if isinstance(names, dict):
        try:
            ordered = sorted(names.items(), key=lambda item: int(item[0]))
        except (TypeError, ValueError):
            ordered = list(names.items())
        return [str(value) for _, value in ordered]
    if isinstance(names, (list, tuple)):
        return [str(value) for value in names]
    return []


def _model_core(model: Any) -> Any:
    core = getattr(model, "module", model)
    if hasattr(core, "model") and hasattr(core.model, "state_dict") and not hasattr(core, "yaml"):
        core = core.model
    return core


def _model_yaml(model: Any) -> dict[str, Any]:
    core = _model_core(model)
    value = getattr(core, "yaml", None)
    if value is None:
        value = getattr(model, "yaml", None)
    if not isinstance(value, dict):
        raise ValueError("The checkpoint does not contain a readable model YAML configuration.")
    return value


def _state_shapes_hash(model: Any) -> str:
    core = _model_core(model)
    shapes = []
    for key, value in sorted(core.state_dict().items()):
        shape = list(value.shape) if hasattr(value, "shape") else []
        shapes.append([key, shape])
    return _digest(shapes)


def _model_signature_from_yaml(path: Path) -> dict[str, Any]:
    config = _load_yaml(path)
    return {
        "config_hash": _digest(_model_config_for_signature(config)),
        "nc": int(config.get("nc", 0)),
        "state_shapes_hash": None,
    }


def _model_signature_from_model(model: Any) -> dict[str, Any]:
    config = _model_yaml(model)
    return {
        "config_hash": _digest(_model_config_for_signature(config)),
        "nc": int(config.get("nc", getattr(model, "nc", 0))),
        "state_shapes_hash": _state_shapes_hash(model),
        "names": _normalize_names(getattr(model, "names", None)),
    }


def _data_signature(path: Path) -> dict[str, Any]:
    config = _load_yaml(path)
    names = _normalize_names(config.get("names"))
    normalized = {
        "path": config.get("path"),
        "train": config.get("train"),
        "val": config.get("val", config.get("test")),
        "nc": int(config.get("nc", len(names))),
        "names": names,
    }
    return {
        "config_hash": _digest(normalized),
        "nc": normalized["nc"],
        "names": names,
        "config": _canonicalize(normalized),
    }


def _checkpoint_model(checkpoint: dict[str, Any], *, require_ema: bool = False) -> Any:
    ema = checkpoint.get("ema")
    if require_ema and ema is None:
        raise ValueError("Checkpoint has no EMA state; it cannot be used with --resume.")
    model = ema if ema is not None else checkpoint.get("model")
    if model is None or not hasattr(model, "state_dict"):
        raise ValueError("Checkpoint does not contain a usable model or EMA state.")
    return model


def _resume_metadata(checkpoint: dict[str, Any]) -> dict[str, Any]:
    train_args = checkpoint.get("train_args")
    if not isinstance(train_args, dict):
        raise ValueError("Checkpoint is missing the train_args dictionary required for Resume.")
    metadata = train_args.get("sfchd_resume")
    if not isinstance(metadata, dict) or metadata.get("schema_version") != RESUME_SCHEMA_VERSION:
        raise ValueError(
            "Checkpoint does not contain the SFCHD full-state Resume metadata. "
            "Use it with --weights for weights-only fine-tuning, or create a new checkpoint."
        )
    return metadata


def _validate_model_and_data(
    checkpoint: dict[str, Any],
    model_yaml: Path,
    data_yaml: Path,
    *,
    resume: bool,
) -> None:
    current_model = _model_signature_from_yaml(model_yaml)
    current_data = _data_signature(data_yaml)
    checkpoint_model = _checkpoint_model(checkpoint, require_ema=resume)
    checkpoint_signature = _model_signature_from_model(checkpoint_model)

    if checkpoint_signature["config_hash"] != current_model["config_hash"]:
        raise ValueError(
            "Model structure mismatch: checkpoint model YAML differs from "
            f"{model_yaml}."
        )
    if checkpoint_signature["nc"] != current_model["nc"]:
        raise ValueError(
            f"Model class-count mismatch: checkpoint nc={checkpoint_signature['nc']} "
            f"but current model nc={current_model['nc']}."
        )
    if checkpoint_signature["nc"] != current_data["nc"]:
        raise ValueError(
            f"Dataset class-count mismatch: model nc={checkpoint_signature['nc']} "
            f"but data nc={current_data['nc']}."
        )

    checkpoint_names = checkpoint_signature.get("names", [])
    if checkpoint_names and checkpoint_names != current_data["names"]:
        raise ValueError(
            "Class-name mismatch between checkpoint and current dataset: "
            f"checkpoint={checkpoint_names}, data={current_data['names']}."
        )

    if resume:
        metadata = _resume_metadata(checkpoint)
        expected_model = metadata.get("model_signature", {})
        expected_data = metadata.get("data_signature", {})
        if expected_model.get("config_hash") != current_model["config_hash"]:
            raise ValueError("Resume checkpoint model fingerprint does not match the current model YAML.")
        if expected_data.get("config_hash") != current_data["config_hash"]:
            raise ValueError("Resume checkpoint dataset configuration does not match the current data YAML.")
        if (
            expected_model.get("state_shapes_hash")
            and expected_model["state_shapes_hash"] != checkpoint_signature["state_shapes_hash"]
        ):
            raise ValueError("Resume checkpoint parameter shapes do not match its saved model fingerprint.")
        if expected_data.get("nc") != current_data["nc"] or expected_data.get("names") != current_data["names"]:
            raise ValueError("Resume checkpoint class metadata does not match the current dataset.")


def _validate_resume_state(path: Path, checkpoint: dict[str, Any]) -> None:
    missing = []
    optimizer = checkpoint.get("optimizer")
    if not isinstance(optimizer, dict) or not optimizer.get("param_groups"):
        missing.append("optimizer")
    if checkpoint.get("ema") is None:
        missing.append("ema")
    if checkpoint.get("scaler") is None:
        train_args = checkpoint.get("train_args", {})
        if bool(train_args.get("amp", True)):
            missing.append("AMP scaler")
    if checkpoint.get("epoch") is None or int(checkpoint.get("epoch", -1)) < 0:
        missing.append("epoch")
    if checkpoint.get("best_fitness") is None:
        missing.append("best_fitness")
    metadata = _resume_metadata(checkpoint)
    if not isinstance(metadata.get("scheduler"), dict):
        missing.append("scheduler")
    if checkpoint.get("updates") is None:
        missing.append("EMA updates")
    if missing:
        raise ValueError(
            f"Checkpoint {path} is not resumable; missing or empty state: {', '.join(missing)}. "
            "The script will not silently fall back to weights-only training."
        )


def _validate_weights_checkpoint(path: Path, checkpoint: dict[str, Any], model_yaml: Path, data_yaml: Path) -> None:
    _validate_model_and_data(checkpoint, model_yaml, data_yaml, resume=False)
    model = _checkpoint_model(checkpoint)
    names = _normalize_names(getattr(model, "names", None))
    data_names = _data_signature(data_yaml)["names"]
    if not names:
        raise ValueError(f"Weights checkpoint {path} has no class-name metadata.")
    if names != data_names:
        raise ValueError(f"Weights checkpoint class names do not match the dataset: {names} != {data_names}.")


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


def _build_resume_trainer():
    """Create a trainer subclass without importing Ultralytics at module import time."""

    import torch
    from torch import optim

    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import one_cycle

    from ultralytics.utils import DEFAULT_CFG

    class SFCHDResumeTrainer(DetectionTrainer):
        """Detection trainer with scheduler metadata and completed-run extension support."""

        def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
            overrides = overrides or {}
            self._requested_epochs = overrides.get("epochs")
            self._requested_data = overrides.get("data")
            self._requested_lr0 = overrides.get("lr0")
            self._resume_checkpoint = None
            self._resume_scheduler_state = None
            self._resume_extension = False
            super().__init__(cfg, overrides, _callbacks)

        def check_resume(self, overrides):
            overrides = overrides or {}
            resume = overrides.get("resume")
            if resume:
                self._resume_checkpoint = _load_checkpoint(Path(resume).expanduser().resolve())
            super().check_resume(overrides)
            if resume:
                if self._requested_epochs is not None:
                    self.args.epochs = int(self._requested_epochs)
                if self._requested_data is not None:
                    self.args.data = self._requested_data
                if self._requested_lr0 is not None:
                    self.args.lr0 = float(self._requested_lr0)

        def save_model(self):
            # BaseTrainer serializes vars(self.args) into train_args. Storing the
            # scheduler and fingerprints there avoids a second 20+ MB disk write.
            self.args.sfchd_resume = {
                "schema_version": RESUME_SCHEMA_VERSION,
                "scheduler": deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None,
                "model_signature": _model_signature_from_model(self.model),
                "data_signature": _data_signature(Path(self.args.data)),
            }
            return super().save_model()

        def resume_training(self, ckpt):
            if ckpt is None or not self.resume:
                return

            checkpoint = self._resume_checkpoint or ckpt
            _validate_resume_state(Path(self.args.resume), checkpoint)
            checkpoint_epoch = int(checkpoint["epoch"])
            trained_epochs = checkpoint_epoch + 1
            if self.epochs <= trained_epochs:
                raise ValueError(
                    f"--epochs must be greater than the checkpoint's completed epoch count "
                    f"({trained_epochs}); received {self.epochs}."
                )

            train_args = checkpoint.get("train_args", {})
            saved_target = int(train_args.get("epochs", trained_epochs))
            if self.epochs < saved_target:
                raise ValueError(
                    f"--epochs ({self.epochs}) cannot be lower than the checkpoint's original target "
                    f"({saved_target}) when using --resume."
                )
            self._resume_extension = self.epochs > saved_target
            self._resume_scheduler_state = deepcopy(_resume_metadata(checkpoint)["scheduler"])

            self._load_checkpoint_state(checkpoint)
            self.start_epoch = trained_epochs

        def _setup_train(self):
            super()._setup_train()
            if self._resume_extension:
                self._rebuild_extension_scheduler()
            elif self._resume_scheduler_state is not None:
                try:
                    self.scheduler.load_state_dict(self._resume_scheduler_state)
                except (KeyError, RuntimeError, ValueError) as exc:
                    raise RuntimeError("Saved scheduler state is incompatible with the current trainer.") from exc

        def _rebuild_extension_scheduler(self):
            """Rebuild the schedule over the remaining target epochs, preserving optimizer momentum."""

            checkpoint = self._resume_checkpoint
            train_args = checkpoint.get("train_args", {})
            saved_lr0 = float(train_args.get("lr0", self.args.lr0))
            new_lr0 = float(self.args.lr0)
            if not math.isfinite(new_lr0) or new_lr0 <= 0:
                raise ValueError(f"lr0 must be a finite positive number, got {new_lr0}.")

            for group in self.optimizer.param_groups:
                previous_initial = float(group.get("initial_lr", group.get("lr", saved_lr0)))
                ratio = previous_initial / saved_lr0 if saved_lr0 else 1.0
                group["initial_lr"] = new_lr0 * ratio
                group["lr"] = new_lr0 * ratio

            remaining_epochs = max(self.epochs - self.start_epoch, 1)
            if self.args.cos_lr:
                learning_rate_fn = one_cycle(1, self.args.lrf, remaining_epochs)
            else:
                learning_rate_fn = lambda index: max(1 - index / remaining_epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf
            self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=learning_rate_fn)

    return SFCHDResumeTrainer


def _validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError(f"epochs must be positive, got {args.epochs}.")
    if args.imgsz <= 0 or args.batch <= 0:
        raise ValueError("imgsz and batch must be positive integers.")
    if args.lr0 is not None and (not math.isfinite(args.lr0) or args.lr0 <= 0):
        raise ValueError(f"lr0 must be a finite positive number, got {args.lr0}.")
    if args.freeze is not None and args.freeze < 0:
        raise ValueError(f"freeze must be non-negative, got {args.freeze}.")
    if (args.resume or args.weights) and args.base_weights is not None:
        raise ValueError("--base-weights cannot be combined with --resume or --weights.")
    if args.resume and args.freeze is not None:
        raise ValueError("--freeze cannot be changed while resuming; use it with --weights for fine-tuning.")


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)

    if args.allow_duplicate_openmp:
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    import torch
    from ultralytics import YOLO

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")
    if not args.model_yaml.is_file():
        raise FileNotFoundError(f"Model YAML not found: {args.model_yaml}")

    from model.scale_yolo import build_scale_yolo, register_scale_module, transfer_yolov8_weights

    device = resolve_device(args.device, torch)
    resume_checkpoint = None
    weights_checkpoint = None
    if args.resume:
        resume_path = args.resume.expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = _load_checkpoint(resume_path)
        _validate_resume_state(resume_path, resume_checkpoint)
        _validate_model_and_data(resume_checkpoint, args.model_yaml, args.data, resume=True)
        trained_epochs = int(resume_checkpoint["epoch"]) + 1
        if args.epochs <= trained_epochs:
            raise ValueError(
                f"--epochs must be greater than the checkpoint's completed epoch count "
                f"({trained_epochs}); received {args.epochs}."
            )
        saved_target = int(resume_checkpoint.get("train_args", {}).get("epochs", trained_epochs))
        if args.epochs < saved_target:
            raise ValueError(
                f"--epochs ({args.epochs}) cannot be lower than the checkpoint's original target "
                f"({saved_target}) when using --resume."
            )
        if args.lr0 is not None:
            if args.epochs <= saved_target:
                raise ValueError("--lr0 is only allowed when extending the checkpoint beyond its original target.")
        register_scale_module()
        model = YOLO(str(resume_path), task="detect")
    elif args.weights:
        weights_path = args.weights.expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Weights checkpoint not found: {weights_path}")
        weights_checkpoint = _load_checkpoint(weights_path)
        _validate_weights_checkpoint(weights_path, weights_checkpoint, args.model_yaml, args.data)
        register_scale_module()
        model = YOLO(str(weights_path), task="detect")
    else:
        base_weights = args.base_weights or DEFAULT_BASE_WEIGHTS
        model = build_scale_yolo(args.model_yaml)
        if base_weights.is_file():
            report = transfer_yolov8_weights(model, base_weights)
            print(f"Transferred base weights: {report}")
        else:
            print(f"Base weights not found; starting from model initialization: {base_weights}")

    config = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
    }
    if args.resume:
        config["resume"] = str(args.resume.expanduser().resolve())
    else:
        config.update(
            {
                "project": str(args.project.resolve()),
                "name": args.name,
            }
        )
        if args.freeze is not None:
            config["freeze"] = args.freeze
        if args.lr0 is not None:
            config["lr0"] = args.lr0
    if args.resume and args.lr0 is not None:
        config["lr0"] = args.lr0

    print(f"Requested device: {args.device}")
    print(f"Resolved device: {device}")
    print("Training configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    if args.resume:
        print(f"  mode: resume ({'extension' if args.epochs > int(resume_checkpoint['train_args']['epochs']) else 'interrupted'})")
    elif args.weights:
        print("  mode: weights-only fine-tuning")
    else:
        print("  mode: fresh training")
    if not args.run:
        print("Dry-run complete. Add --run to start training.")
        return

    trainer = _build_resume_trainer()
    model.train(trainer=trainer, **config)


if __name__ == "__main__":
    main()
