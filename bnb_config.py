import torch
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                          # 4비트 로드 활성화
    bnb_4bit_quant_type="nf4",                  # NF4 코드북 사용
    bnb_4bit_compute_dtype=torch.bfloat16,      # 연산은 BF16으로
    bnb_4bit_use_double_quant=True,             # Double Quantization 활성화
)
