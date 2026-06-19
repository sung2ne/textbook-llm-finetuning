"""Liger Kernel 통합."""
from liger_kernel.transformers import apply_liger_kernel_to_llama

# Llama 계열 모델에 Liger Kernel 적용 (모델 로드 전에 호출)
apply_liger_kernel_to_llama(
    rope=True,          # RoPE 임베딩 최적화
    cross_entropy=True, # Cross Entropy loss 최적화
    fused_linear_cross_entropy=True,  # LM head + CE 융합
    rms_norm=True,      # RMSNorm 최적화
    swiglu=True,        # SwiGLU 활성화 최적화
)

# 이후 일반적인 방식으로 모델 로드
from transformers import AutoModelForCausalLM
import torch

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Meta-Llama-3-8B",
    torch_dtype=torch.bfloat16,
)
