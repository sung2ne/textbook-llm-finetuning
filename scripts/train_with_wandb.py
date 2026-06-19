"""W&B 통합 학습 스크립트."""
import os
import wandb
from transformers import TrainingArguments, Trainer
from trl import SFTTrainer

# W&B 초기화
os.environ["WANDB_PROJECT"] = "llama3-korean-finetune"
os.environ["WANDB_LOG_MODEL"] = "checkpoint"  # 체크포인트를 W&B에 저장

training_args = TrainingArguments(
    output_dir="./output",
    # W&B 리포트 활성화
    report_to="wandb",
    run_name="llama3-8b-koalpaca-rank16-bf16",  # 실험 이름

    # 로깅 빈도
    logging_steps=10,           # 10 스텝마다 지표 기록
    eval_strategy="steps",
    eval_steps=100,             # 100 스텝마다 평가

    # 체크포인트
    save_strategy="steps",
    save_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    # 조기 종료 (EarlyStoppingCallback과 함께 사용)
    # early_stopping_patience=3,  # Trainer는 callback으로 처리
)
