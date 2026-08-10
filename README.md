# SFCHD YOLOv8s + SCALE

이 저장소는 SFCHD-SCALE 전처리 모듈을 YOLOv8s 백본 앞에 연결한 객체
검출 모델과 학습 스크립트를 포함합니다.

SCALE 전용 학습 체크포인트는 포함되어 있지 않습니다. `weights/yolo8s.pt`는
호환되는 YOLOv8s 계층을 초기화할 때 사용하는 기본 가중치입니다.

영문 원문 문서는 [docs/README_eng.md](docs/README_eng.md)에 있습니다.

## 데이터셋

사용 클래스는 다음 7개이며 ID 순서는 고정되어 있습니다.

```text
0 person
1 helmet
2 self_clothes
3 safety_clothes
4 head
5 blur_head
6 blur_clothes
```

최종 데이터셋은 다음 YOLO 형식으로 구성되어 있습니다.

```text
dataset/
├─ data.yaml
├─ classes.txt
├─ images/
│  ├─ train/
│  └─ val/
└─ labels/
   ├─ train/
   └─ val/
```

`192.168.2.<번호>`가 같은 파일은 하나의 동영상으로 간주하여 train/val에
흩어지지 않도록 분할했습니다. 현재 구성은 train 9,625개, val 2,406개이며
이미지와 라벨은 각각 정확히 대응합니다.

## 설치 및 기본 검증

명령은 저장소 루트에서 실행합니다.

```powershell
python -m pip install -r requirements.txt
python scripts/validate_dataset.py
```

Intel XPU를 사용하려면 일반 CPU용 PyTorch가 아닌 Intel XPU를 지원하는
PyTorch 빌드가 설치되어 있어야 합니다. 설치 후 다음 명령으로 확인합니다.

```powershell
python -c "import torch; print(torch.__version__); print('xpu_available=', hasattr(torch, 'xpu') and torch.xpu.is_available())"
```

`xpu_available=True`가 출력되어야 XPU 학습을 사용할 수 있습니다.

## 학습 전 모델 빌드 검증

학습하지 않고 SCALE 모델 생성, 기본 가중치 전이, 더미 forward를 확인하려면
다음 명령을 실행합니다.

```powershell
python scripts/build_scale_yolo.py
```

검증 결과는 `artifacts/model_summary.json`에 저장됩니다.

## CPU/CUDA/XPU 학습

권장 학습 진입점은 `scripts/train_scale_yolo_acc.py`입니다. 이 파일은 CPU,
CUDA, Intel XPU를 하나의 인터페이스로 지원합니다.

### 먼저 dry-run 실행

`--run`을 지정하지 않으면 실제 학습을 시작하지 않고 모델과 설정만
확인합니다.

```powershell
python scripts/train_scale_yolo_acc.py --device auto
```

`--device auto`의 선택 순서는 다음과 같습니다.

1. Intel XPU: `xpu:0`
2. CUDA: `cuda:0`
3. CPU: `cpu`

전체 옵션은 다음 명령으로 확인할 수 있습니다.

```powershell
python scripts/train_scale_yolo_acc.py --help
```

### 실제 학습 시작

Intel XPU에서 학습:

```powershell
python scripts/train_scale_yolo_acc.py --run --device xpu:0 --epochs 100 --imgsz 640 --batch 16
```

CUDA에서 학습:

```powershell
python scripts/train_scale_yolo_acc.py --run --device cuda:0 --epochs 100 --imgsz 640 --batch 16
```

CPU에서 학습:

```powershell
python scripts/train_scale_yolo_acc.py --run --device cpu --epochs 100 --imgsz 640 --batch 2
```

사용 가능한 장치를 자동으로 선택하며 학습:

```powershell
python scripts/train_scale_yolo_acc.py --run --device auto --epochs 100 --imgsz 640 --batch 16
```

실제 학습을 시작하려면 반드시 `--run`을 지정해야 합니다. 기본 결과는
다음 위치에 저장됩니다.

```text
runs/yolov8s_scale_sfchd_acc/
```

출력 폴더와 실행 이름을 변경하려면 `--project`, `--name`을 사용합니다.

```powershell
python scripts/train_scale_yolo_acc.py --run --device xpu:0 `
    --project runs --name sfchd_xpu_exp01
```

### 학습 모드

기본 실행은 `weights/yolo8s.pt`에서 호환되는 YOLOv8s 계층을 전이한 뒤
새 학습을 시작합니다.

중단된 학습을 이어서 실행하려면 전체 상태가 저장된 `last.pt`를 사용합니다.
`--epochs`는 이번 실행에서 추가할 epoch 수가 아니라 **총 목표 epoch**입니다.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --resume runs/sfchd_xpu_exp01/weights/last.pt `
    --epochs 100 --device xpu:0
```

100 epoch을 완료한 뒤 50 epoch을 더 학습하려면 총 목표를 150으로 지정합니다.
완료된 checkpoint에서는 optimizer momentum은 복원하고 scheduler를 남은 epoch
기준으로 재구성합니다.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --resume runs/sfchd_xpu_exp01/weights/last.pt `
    --epochs 150 --lr0 0.001 --device xpu:0
```

`best.pt`를 사용한 새 데이터셋 파인튜닝은 `--weights`를 사용합니다. 이 모드는
모델 가중치만 불러오며 optimizer와 scheduler는 새로 초기화합니다.

```powershell
python scripts/train_scale_yolo_acc.py --run `
    --weights runs/sfchd_xpu_exp01/weights/best.pt `
    --data dataset/new_data.yaml --name sfchd_finetune01 `
    --freeze 1 --lr0 0.001 --device cuda:0
```

`--resume`와 `--weights`는 함께 사용할 수 없으며, `--base-weights`는 새
학습의 기본 YOLO 백본 초기화에만 사용합니다. Resume에는 모델 구조, 클래스 수,
클래스 이름, 데이터셋 설정이 checkpoint와 일치해야 합니다. 기존에 생성된
checkpoint에 optimizer·EMA·scheduler 상태가 없으면 자동으로 weights-only로
전환하지 않고 오류를 표시합니다. 그런 파일을 사용하려면 명시적으로
`--weights`를 지정해야 합니다.

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---:|---|
| `--device` | `auto` | `auto`, `cpu`, `cuda:0`, `xpu:0` |
| `--run` | 미지정 | 실제 학습 시작. 없으면 dry-run |
| `--epochs` | `100` | 새 학습/Resume의 총 목표 epoch 수 |
| `--imgsz` | `640` | 입력 이미지 크기 |
| `--batch` | `16` | 배치 크기. 메모리 부족 시 줄임 |
| `--data` | `dataset/data.yaml` | YOLO 데이터셋 설정 |
| `--model-yaml` | `model/yolov8s_scale.yaml` | SCALE 모델 정의 |
| `--base-weights` | `weights/yolo8s.pt` | 새 학습용 기본 YOLOv8s 가중치 |
| `--weights` | 미지정 | 모델 가중치만 불러오는 새 파인튜닝 |
| `--resume` | 미지정 | 전체 상태를 복원하는 학습 재개/연장 |
| `--lr0` | 자동 | 초기 learning rate override; 완료 후 연장 또는 새 학습에 사용 |
| `--freeze` | 미지정 | 처음부터 freeze할 모델 레이어 수; 새 학습/weights 모드용 |
| `--project` | `runs` | 학습 결과 상위 폴더 |
| `--name` | `yolov8s_scale_sfchd_acc` | 학습 실행 이름 |

### OpenMP 오류

실행 초기에 `OMP: Error #15` 또는 중복 `libiomp5md.dll` 오류가 발생하면
다음 옵션으로 임시 우회할 수 있습니다.

```powershell
python scripts/train_scale_yolo_acc.py `
    --allow-duplicate-openmp --device auto
```

실제 학습을 시작하려면 위 명령에 `--run`을 추가합니다. 이 옵션은 충돌하는
OpenMP 런타임을 강제로 허용하는 안전하지 않은 우회책이므로, 장시간 학습에는
Python 환경의 중복 OpenMP 설치를 해결하는 것을 권장합니다.

명시적으로 `xpu:0`을 선택했는데 backend unavailable 오류가 발생하면 Intel
XPU 지원 PyTorch가 설치되어 있는지와 `torch.xpu.is_available()` 결과를
확인해야 합니다. 명시한 장치를 사용할 수 없을 때 스크립트가 CPU로 조용히
전환하지 않는 것은 의도된 동작입니다.
