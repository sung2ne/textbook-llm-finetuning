from trl import SFTTrainer
from transformers import TrainingArguments

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=True,              # 짧은 시퀀스를 하나로 묶어 패딩 최소화
    dataset_num_proc=4,        # 전처리 병렬화
    args=TrainingArguments(
        output_dir="./output",
        dataloader_num_workers=4,  # DataLoader 병렬화
        dataloader_pin_memory=True,
    ),
)
