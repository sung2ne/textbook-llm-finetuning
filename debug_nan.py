import torch

# 그래디언트 NaN 디버깅
for name, param in model.named_parameters():
    if param.grad is not None and torch.isnan(param.grad).any():
        print(f"NaN gradient: {name}")
