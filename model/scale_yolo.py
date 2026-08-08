"""Ultralytics integration for the SCALE front-end."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from torch import Tensor, nn

from .scale import PArallel_Attention_double_SA


class ScaleFrontEnd(nn.Module):
    """SCALE layer with a zero-argument constructor for model YAML parsing."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = PArallel_Attention_double_SA(in_channels=32)

    def forward(self, x: Tensor) -> Tensor:
        return self.scale(x)


def register_scale_module() -> None:
    """Make ``ScaleFrontEnd`` visible to Ultralytics' YAML parser.

    This runtime registration avoids editing the installed Ultralytics package.
    It must be called before constructing a YOLO model from the custom YAML.
    """

    try:
        from ultralytics.nn import tasks
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Ultralytics is required. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    tasks.ScaleFrontEnd = ScaleFrontEnd


def build_scale_yolo(model_yaml: str | Path):
    """Build a YOLO detector from the SCALE-enabled model YAML."""

    register_scale_module()
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Ultralytics is required. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    return YOLO(str(model_yaml), task="detect")


def _model_state_dict(model: Any) -> dict[str, Tensor]:
    core = getattr(model, "model", model)
    return core.state_dict()


def transfer_yolov8_weights(
    target_model: Any,
    base_weights: str | Path,
    layer_offset: int = 1,
) -> dict[str, int | str]:
    """Transfer compatible YOLO weights after inserting SCALE at layer zero.

    The original YOLO layers are shifted by one index in the custom model.
    Parameters with incompatible shapes, including the original class head,
    are intentionally skipped.
    """

    register_scale_module()
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Ultralytics is required. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    base_model = YOLO(str(base_weights), task="detect")
    source_state = _model_state_dict(base_model)
    target_state = _model_state_dict(target_model)
    transferred: dict[str, Tensor] = {}
    skipped_shape = 0
    skipped_missing = 0

    pattern = re.compile(r"^model\.(\d+)(\..*)?$")
    for source_key, value in source_state.items():
        match = pattern.match(source_key)
        if not match:
            candidate_key = source_key
        else:
            candidate_key = f"model.{int(match.group(1)) + layer_offset}{match.group(2) or ''}"

        if candidate_key not in target_state:
            skipped_missing += 1
            continue
        if target_state[candidate_key].shape != value.shape:
            skipped_shape += 1
            continue
        transferred[candidate_key] = value

    core = getattr(target_model, "model", target_model)
    core.load_state_dict(transferred, strict=False)
    return {
        "source": str(base_weights),
        "transferred": len(transferred),
        "skipped_missing": skipped_missing,
        "skipped_shape": skipped_shape,
    }


__all__ = [
    "ScaleFrontEnd",
    "build_scale_yolo",
    "register_scale_module",
    "transfer_yolov8_weights",
]
