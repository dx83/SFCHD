# temp 에 있는 데이터셋을 dataset_ 을 참고해서 dataset 폴더를 만들어 새 데이터셋을 만들어라
# 고려 사항
1. 192.168.2.번호 : 이 번호가 같은 데이터들은 하나의 동영상이다.
그래서 train과 val을 나눌 때 흩어지지 않게 하라.
2. 원본 보존


python scripts/train_scale_yolo_acc.py --run --device cuda:1 --epochs 100 --imgsz 640 --batch 32



python scripts/train_scale_yolo_acc.py `
    --run `
    --device cuda:0 `
    --epochs 150 `
    --imgsz 640 `
    --batch 32 `
    --base-weights weights/yolo8s.pt `
    --name sfchd_rtx6000ada_150

uv run python scripts/train_scale_yolo_acc.py --run --device cuda:1 --epochs 150 --imgsz 640 --batch 32 --base-weights weights/yolo8s.pt --name sfchd_rtx6000ada_150


# 현재 학습한 모델로 실시간 객체 탐지를 해야 하는데
runs\yolov8s_scale_sfchd_first\weights\best.pt
demo/demo_video.mp4

제일 간단한 방법

python -c "from model.scale_yolo import register_scale_module; register_scale_module(); from ultralytics import YOLO; YOLO(r'runs\yolov8s_scale_sfchd_first\weights\best.pt').predict(source=r'demo\demo_video.mp4', device='cpu', conf=0.25, show=True, save=True)"

python -c "from model.scale_yolo import register_scale_module; register_scale_module(); from ultralytics import YOLO; YOLO(r'runs\yolov8s_scale_sfchd_first\weights\best.pt').predict(source=r'demo\demo_video.mp4', device='cpu', conf=0.25, vid_stride=60, show=True, save=True)"




# 앞으로 해야 할 일 자문

## 현재 최종 목적
스마트폰 앱으로 카메라를 이용해 실시간 객체 탐지
탐지 목록 : 사람, 안전모, 안전조끼 등

## 지금까지 한 작업
1. yolo를 이용한 객체 탐지 모델을 학습시켜서 best.pt 파일 생성 (epochs 100)
2. 예측 확인, 실시간 동영상 예측 확인
3. 현재 옵션 조정해서 새로 학습중 (epochs 150)

## 원하는 작업
fastapi, react 이용,
안드로이드 스튜디오를 이용한 앱 개발,
ai 프로세서를 디바이스에서 할지 서버에서 할지 여부,

## 당장 원하는 작업
일단 fastapi 와 react를 이용해서 업로드한 동영상 객체 탐지

## 그외 내가 생각하지 못한 부분 자문


권장 웹 MVP 구조

영상 추론은 요청 한 번 안에서 기다리는 동기 방식보다 비동기 작업으로 처리해야 합니다.

React가 영상을 업로드
FastAPI가 job_id를 즉시 반환
GPU 워커가 백그라운드에서 영상 처리
React가 진행률 조회
완료되면 결과 영상 재생 및 탐지 통계 표시

FastAPI의 UploadFile은 대용량 파일을 multipart/form-data로 받는 데 적합합니다. 반면 공식 문서도 무거운 연산은 단순 BackgroundTasks보다 Celery 같은 별도 작업 시스템을 고려하라고 안내합니다. 초기에는 Redis + RQ 또는 Celery + 단일 GPU 워커면 충분합니다. FastAPI 파일 업로드, FastAPI 백그라운드 작업

최소 API
POST   /api/jobs
GET    /api/jobs/{job_id}
GET    /api/jobs/{job_id}/result
DELETE /api/jobs/{job_id}

응답 예시
{
  "job_id": "abc123",
  "status": "processing",
  "progress": 42,
  "model_version": "scale-yolo-100e-v1",
  "result_video_url": null,
  "summary": null
}

결과에는 영상뿐만 아니라 다음 JSON도 보관하는 것이 좋습니다.

검출 시간 timestamp
클래스명
confidence
bounding box
track_id
사용한 모델 버전
conf, iou, imgsz 설정

단순히 모든 프레임의 사람 검출 수를 더하면 같은 사람을 수백 번 집계하게 됩니다. 사람 수나 출입 수를 표시하려면 ByteTrack 같은 추적기를 붙여 track_id 기준으로 계산해야 합니다.






첫 MVP에서는 Redis/RQ/Celery를 도입하지 않습니다. 단일 사용자·단일 서버를 전제로 구현하되, API는 job_id 기반 비동기 구조로 설계해 주세요. GPU 추론 작업은 항상 하나만 실행하고, 처리 중 추가 업로드는 대기시키거나 명확한 busy 응답을 반환해 주세요. 추후 다중 사용자 지원 시 내부 실행부만 Redis + RQ로 교체할 수 있도록 추론 로직과 API를 분리해 주세요.

첫 MVP는 노트북의 Docker Compose 환경에서 실행해 주세요. 노트북에서는 GPU를 사용하지 않을 것이므로 NVIDIA Container Toolkit, CUDA 및 GPU passthrough 설정은 제외합니다. FastAPI 백엔드와 React 프런트엔드를 컨테이너로 구성하고 Redis/RQ/Celery는 도입하지 않습니다. CPU 추론을 기본으로 하며, GPU 작업은 동시에 하나만 실행한다는 표현 대신 추론 작업을 한 번에 하나씩만 처리해 주세요. 처리 중 추가 업로드에는 busy 응답을 반환해 주세요. 모델 파일과 업로드·결과 디렉터리는 볼륨으로 연결하고, 포트·경로·추론 간격·디바이스(cpu)는 환경변수로 분리해 주세요. 추후 GPU 서버 배포 시 추론 디바이스만 변경할 수 있도록 모델 로딩 및 추론 코드를 실행 환경과 분리해 주세요.    
