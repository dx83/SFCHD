import torch

import torch

print("시작")
print("PyTorch 버전:", torch.__version__)

has_xpu = hasattr(torch, "xpu")
print("XPU API 포함:", has_xpu)

xpu_available = has_xpu and torch.xpu.is_available()
print("XPU 사용 가능:", xpu_available)

if xpu_available:
    print("XPU 개수:", torch.xpu.device_count())
    print("XPU 장치:", torch.xpu.get_device_name(0))
