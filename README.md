# SFCHD YOLOv8s + SCALE

This folder contains a trainable YOLOv8s detection architecture with the
published SFCHD-SCALE front-end inserted before the YOLO backbone.

No SCALE checkpoint is included by the upstream project, so this project does
not contain a trained `best.pt`. The supplied `weights/yolo8s.pt` is only the
base YOLOv8s checkpoint used for optional compatible-layer initialization.

## Dataset

The prepared dataset uses all seven SFCHD classes in the original ID order:

```text
0 person
1 helmet
2 self_clothes
3 safety_clothes
4 head
5 blur_head
6 blur_clothes
```

The source dataset is copied into `dataset/images/{train,val}` and
`dataset/labels/{train,val}`. The split is derived from the source
`new_split_yolo/train.txt` and `val.txt` files by basename.

## Setup

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_dataset.py
python scripts/validate_dataset.py
```

## Build without training

```powershell
python scripts/build_scale_yolo.py
```

This registers the custom SCALE layer, builds the model YAML, transfers only
shape-compatible YOLOv8s parameters, runs a dummy forward pass, and writes
`artifacts/model_summary.json`. It does not call `model.train()`.

## Future training

The training entry point is deliberately dry-run by default:

```powershell
python scripts/train_scale_yolo.py
```

To start an actual training run later, explicitly add `--run`:

```powershell
python scripts/train_scale_yolo.py --run --epochs 100 --imgsz 640 --batch 16 --device 0
```

Training results will be written below `runs/`; this implementation step does
not start that command.
