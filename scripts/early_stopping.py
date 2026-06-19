"""EarlyStoppingCallback 설정."""
from transformers import EarlyStoppingCallback, Trainer

# patience=3: eval_loss가 3번 연속 개선되지 않으면 종료
early_stopping = EarlyStoppingCallback(
    early_stopping_patience=3,
    early_stopping_threshold=0.001,  # 최소 개선 폭
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    callbacks=[early_stopping],
)
