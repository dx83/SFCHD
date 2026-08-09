# temp 에 있는 데이터셋을 dataset_ 을 참고해서 dataset 폴더를 만들어 새 데이터셋을 만들어라
# 고려 사항
1. 192.168.2.번호 : 이 번호가 같은 데이터들은 하나의 동영상이다.
그래서 train과 val을 나눌 때 흩어지지 않게 하라.
2. 원본 보존


python scripts/train_scale_yolo_acc.py --run --device cuda:1 --epochs 100 --imgsz 640 --batch 32




같은 데이터셋으로 학습을 더 이어갈 거라면 **파인튜닝보다 추가 학습(Resume)**을 추천합니다.

  - last.pt: optimizer·scheduler 상태까지 이어서 학습
  - best.pt: 성능이 가장 좋았던 모델. 새 데이터셋 파인튜닝이나 추론에 사용

  권장 순서:

  1. RTX 6000 Ada에서 100 epoch 학습
  2. 검증 mAP가 계속 상승하면 총 150~200 epoch까지 Resume
  3. 새 환경·새 데이터셋이면 best.pt로 20~50 epoch 파인튜닝

  현재 train_scale_yolo_acc.py에는 --resume 옵션이 없습니다. 또한 기존 --base-weights에 best.pt를 넣는 방식은 custom SCALE 모델 가중치를 기본 YOLO 가중치처
  럼 처리하므로 그대로 사용하면 안 됩니다.

  추가 학습을 제대로 하려면 스크립트에 --resume, --lr0, --freeze 옵션을 추가하는 방식이 적절합니다.