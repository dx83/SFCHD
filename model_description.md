# YOLOv8s + SCALE 모델 실행 결과 및 오류 진단

이 문서는 `scripts/train_scale_yolo_acc.py`를 Intel XPU에서 실행한 로그를
기준으로 모델 구성, 데이터셋 인식 결과, 경고 메시지, 최종 오류를 정리한
문서입니다.

이 문서 작성 과정에서는 학습 코드나 데이터셋을 수정하지 않았습니다.

## 실행 명령

```powershell
python scripts/train_scale_yolo_acc.py --run --device xpu:0 --epochs 1 --imgsz 640 --batch 16
```

## 정상적으로 확인된 내용

### XPU 인식

다음 출력으로 Intel XPU가 정상적으로 인식된 것을 확인했습니다.

```text
torch-2.13.0+xpu
XPU:0 (Intel(R) Arc(TM) Graphics)
Requested device: xpu:0
Resolved device: xpu:0
```

따라서 이번 실패는 XPU 미인식이나 CPU 폴백 문제가 아닙니다.

### 모델 구성

```text
YOLOv8s_scale summary:
165 layers
11,377,188 parameters
11,377,172 gradients
224.1 GFLOPs
```

SCALE 전처리 모듈이 포함된 YOLOv8s 모델이 정상적으로 생성되었습니다.

기본 YOLOv8s 가중치 전이 결과는 다음과 같습니다.

```text
transferred: 349
skipped_missing: 0
skipped_shape: 6
```

호환되는 349개 계층의 가중치가 전이되었고, shape이 맞지 않는 6개 계층은
의도적으로 제외되었습니다.

### 데이터셋 인식

데이터셋 경로 수정 후 train/val 데이터가 정상적으로 발견되었습니다.

```text
train: 9,625 images, 0 backgrounds, 0 corrupt
val:   2,406 images, 0 backgrounds, 0 corrupt
```

라벨 캐시도 정상적으로 생성되었습니다.

```text
dataset/labels/train.cache
dataset/labels/val.cache
```

따라서 이번 오류는 데이터셋 경로, 이미지 누락, 라벨 누락, 손상 파일 때문에
발생한 것이 아닙니다.

## 경고 메시지 진단

### Ultralytics 업데이트 안내

```text
New ... ultralytics/8.4.116 available
```

현재 설치 버전은 `8.4.115`이고 업데이트 가능 버전이 `8.4.116`이라는 안내입니다.
학습 실패의 원인은 아닙니다.

### AMP 검사 실패

```text
ERROR AMP: checks failed.
Anomalies were detected with AMP on your system...
AMP will be disabled during training.
```

XPU 환경의 AMP 검사에서 수치 이상이 발견되어 AMP가 자동으로 비활성화된
상태입니다. 치명적인 종료 오류는 아니지만, AMP를 사용하지 못하므로 학습
속도와 메모리 사용량에 영향을 줄 수 있습니다.

- yolo26n.py : Ultralytics 가 AMP(자동 혼합 정밀도) 검사 과정에서 자동 다운로드한 사전학습 모델
    - yolo26 Nano 모델, COCO 데이터셋으로 사전학습된 가중치

### 이미지 접근 속도 경고

```text
WARNING train: Slow image access detected
WARNING val: Slow image access detected
```

초기 파일 접근 속도가 느렸다는 성능 경고입니다. 이후에는 `Fast image access`로
전환되었으므로 최종 학습 실패의 직접 원인은 아닙니다.

### Optimizer 설정 안내

```text
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and 'momentum=0.937'
```

`optimizer=auto`가 활성화되어 지정된 `lr0`, `momentum` 대신 자동으로 값을
선택했다는 의미입니다. 오류가 아닙니다.

## 최종 오류 진단

핵심 로그는 다음과 같습니다.

```text
WARNING XPU out of memory with batch=16.
Reducing to batch=8 and retrying

WARNING XPU out of memory with batch=8.
Reducing to batch=4 and retrying

RuntimeError: level_zero backend failed with error: 40
(UR_RESULT_ERROR_OUT_OF_RESOURCES)
```

최종 traceback의 실패 위치는 다음 동작입니다.

```text
batch[k] = v.to(self.device, non_blocking=...)
```

이는 CPU에서 읽은 배치 데이터를 Intel XPU로 전송하는 과정에서 Level Zero
백엔드가 필요한 GPU/XPU 리소스를 확보하지 못했다는 뜻입니다. Ultralytics가
batch를 16에서 8, 다시 4로 자동 축소했지만, batch 4에서도 XPU 리소스 부족이
해결되지 않아 종료되었습니다.

### 원인으로 판단되는 항목

1. 640×640 입력과 SCALE 모듈을 포함한 11.3M 파라미터 모델이 XPU 메모리를 많이 사용함
2. 초기 batch size 16이 Intel Arc Graphics의 사용 가능한 XPU 메모리를 초과함
3. batch를 4까지 줄인 뒤에도 XPU 리소스가 부족하거나 메모리 단편화가 발생함
4. `workers=8`과 pin-memory 데이터 로딩이 XPU/Level Zero의 공유 리소스 부담을 증가시켰을 가능성이 있음

## 부수적으로 발생한 스레드 오류

```text
Exception in thread Thread-29 (_pin_memory_loop):
RuntimeError: Couldn't open shared event
```

이 오류는 주된 원인이 아니라, 앞서 Level Zero XPU 리소스 오류가 발생한 뒤
pin-memory 스레드가 종료되는 과정에서 발생한 2차 오류로 판단됩니다.

## 학습 완료 여부

```text
Starting training for 1 epochs...
```

까지는 도달했지만 첫 epoch의 배치 처리 중 종료되었습니다. 따라서 이번 실행은
정상적인 학습 완료가 아니며, 생성된 실행 폴더의 결과 지표나 체크포인트를
완료된 학습 결과로 해석하면 안 됩니다.

로그에 표시된 실행 폴더는 다음과 같습니다.

```text
runs/yolov8s_scale_sfchd_xpu-2/
```

## 결론

이번 실행은 다음 순서로 진행되었습니다.

```text
XPU 인식 성공
→ SCALE 모델 생성 성공
→ 기본 가중치 전이 성공
→ 데이터셋 스캔 성공
→ AMP 자동 비활성화
→ batch 16, 8, 4에서 연속 XPU 리소스 부족
→ Level Zero UR_RESULT_ERROR_OUT_OF_RESOURCES로 학습 중단
```

최종 오류의 핵심 원인은 **Intel XPU의 메모리 또는 실행 리소스 부족**이며,
데이터셋 경로나 모델 파일을 찾지 못한 오류는 아닙니다.
