"""Transformers TrainingArguments 스케줄러 설정."""
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,

    # 학습률 설정
    learning_rate=2e-4,          # QLoRA 권장값
    lr_scheduler_type="cosine",  # cosine annealing
    warmup_ratio=0.03,           # 전체 스텝의 3% warmup

    # 저장 설정
    save_strategy="steps",
    save_steps=100,
    eval_strategy="steps",
    eval_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)
