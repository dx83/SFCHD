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

## Training with CPU, CUDA, or Intel XPU

Use `scripts/train_scale_yolo_acc.py` for accelerator-aware training. The
script supports CPU, CUDA, and Intel XPU through the same command line
interface.

### Requirements

Run the commands from the repository root. The following files must exist:

- `dataset/data.yaml`
- `model/yolov8s_scale.yaml`
- `weights/yolo8s.pt` (optional; used for compatible-layer initialization)

The standard `requirements.txt` installation may provide a CPU-only PyTorch
build. To use Intel XPU, install a PyTorch build that includes Intel XPU
support for the target machine, then verify it with:

```powershell
python -c "import torch; print(torch.__version__); print('xpu_available=', hasattr(torch, 'xpu') and torch.xpu.is_available())"
```

### Dry-run first

The script does not start training unless `--run` is explicitly supplied. Use
this command to build the model, transfer compatible base weights, resolve the
device, and print the configuration without creating a training run:

```powershell
python scripts/train_scale_yolo_acc.py --device auto
```

With `--device auto`, the selection order is:

1. Intel XPU (`xpu:0`)
2. CUDA (`cuda:0`)
3. CPU (`cpu`)

To inspect all available options:

```powershell
python scripts/train_scale_yolo_acc.py --help
```

### Start training

Start training on Intel XPU:

```powershell
python scripts/train_scale_yolo_acc.py --run --device xpu:0 --epochs 100 --imgsz 640 --batch 16
```

Start training on CUDA:

```powershell
python scripts/train_scale_yolo_acc.py --run --device cuda:0 --epochs 100 --imgsz 640 --batch 16
```

Start training on CPU:

```powershell
python scripts/train_scale_yolo_acc.py --run --device cpu --epochs 100 --imgsz 640 --batch 2
```

For automatic device selection, use:

```powershell
python scripts/train_scale_yolo_acc.py --run --device auto --epochs 100 --imgsz 640 --batch 16
```

The default output directory is:

```text
runs/yolov8s_scale_sfchd_acc/
```

Change the output location or run name with `--project` and `--name`:

```powershell
python scripts/train_scale_yolo_acc.py --run --device xpu:0 `
    --project runs --name sfchd_xpu_exp01
```

### Training modes

The default mode starts a new run after transferring compatible YOLOv8s
layers from `weights/yolo8s.pt`.

To continue an interrupted run, use a full-state `last.pt` checkpoint. The
`--epochs` value is the **total target epoch count**, not the number of new
epochs to add.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --resume runs/sfchd_xpu_exp01/weights/last.pt `
    --epochs 100 --device xpu:0
```

To extend a completed 100-epoch run by 50 epochs, set the total target to
150. The optimizer momentum is restored, while the scheduler is rebuilt over
the remaining epochs.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --resume runs/sfchd_xpu_exp01/weights/last.pt `
    --epochs 150 --lr0 0.001 --device xpu:0
```

For new-dataset fine-tuning, use `--weights`. This loads model weights only;
the optimizer and scheduler are initialized for the new run.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --weights runs/sfchd_xpu_exp01/weights/best.pt `
    --data dataset/new_data.yaml --name sfchd_finetune01 `
    --freeze 1 --lr0 0.001 --device cuda:0
```

`--resume` and `--weights` are mutually exclusive. `--base-weights` is kept
for fresh-run YOLO backbone initialization only. Resume validates the model
structure, class count, class names, and dataset configuration against the
checkpoint. If a checkpoint lacks optimizer, EMA, scheduler, or other full
Resume state, the script fails instead of silently falling back to
weights-only training; use it explicitly with `--weights` instead.

### Common options

| Option | Default | Description |
|---|---:|---|
| `--device` | `auto` | `auto`, `cpu`, `cuda:0`, or `xpu:0` |
| `--run` | off | Required to start training; without it the command is a dry-run |
| `--epochs` | `100` | Total target epochs for fresh training or Resume |
| `--imgsz` | `640` | Input image size |
| `--batch` | `16` | Batch size; reduce it when memory is insufficient |
| `--data` | `dataset/data.yaml` | YOLO dataset configuration |
| `--model-yaml` | `model/yolov8s_scale.yaml` | SCALE model definition |
| `--base-weights` | `weights/yolo8s.pt` | Base YOLOv8s weights for fresh runs |
| `--weights` | unset | Start a new weights-only fine-tuning run |
| `--resume` | unset | Resume or extend a full-state training run |
| `--lr0` | automatic | Initial learning-rate override |
| `--freeze` | unset | Number of initial layers to freeze for fresh/weights modes |
| `--project` | `runs` | Parent directory for training results |
| `--name` | `yolov8s_scale_sfchd_acc` | Name of the training run |

### OpenMP startup error

If startup fails with `OMP: Error #15` about duplicate `libiomp5md.dll`
runtime libraries, the script provides an explicit temporary workaround:

```powershell
python scripts/train_scale_yolo_acc.py `
    --allow-duplicate-openmp --device auto
```

Add `--run` to that command to start training. This workaround is unsafe and
can cause crashes or silent numerical issues; fixing the conflicting Python
environment is preferred for long training runs.

If `xpu:0` is requested but the backend is unavailable, install an
XPU-enabled PyTorch build and confirm that `torch.xpu.is_available()` returns
`True`. The script intentionally fails instead of silently falling back when
an explicitly requested device is unavailable.
