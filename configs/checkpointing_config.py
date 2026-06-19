"""Gradient Checkpointing 설정."""
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./output",
    gradient_checkpointing=True,
    # gradient_checkpointing_kwargs: 추가 설정 (선택)
    gradient_checkpointing_kwargs={"use_reentrant": False},
    # use_reentrant=False: 새 API 사용 (PyTorch 2.0 이상 권장)
)
