import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
print("XPU available:", xpu_available)

if xpu_available:
    print("XPU device count:", torch.xpu.device_count())
    print("Current XPU device:", torch.xpu.current_device())
    print("XPU device name:", torch.xpu.get_device_name(torch.xpu.current_device()))
else:
    print("No XPU device detected.")

