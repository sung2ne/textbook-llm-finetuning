"""Mixed precision 설정."""
from transformers import TrainingArguments

# BF16 권장 설정 (Ampere 이상)
args_bf16 = TrainingArguments(
    output_dir="./output",
    bf16=True,
    fp16=False,
    # bf16_full_eval: 평가도 BF16으로 (기본값 False)
    bf16_full_eval=True,
)

# FP16 설정 (Turing 이하, V100 등)
args_fp16 = TrainingArguments(
    output_dir="./output",
    fp16=True,
    bf16=False,
    fp16_opt_level="O1",  # 안전한 수준의 최적화
)
