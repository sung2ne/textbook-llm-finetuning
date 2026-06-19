import torch
from datasets import load_dataset
from unsloth import FastLanguageModel
from transformers import TrainingArguments
from trl import SFTTrainer

# ── 1. 설정값 ────────────────────────────────────────────────────
MODEL_ID = "beomi/Llama-3-Open-Ko-8B"   # Llama-3-Korean 8B
OUTPUT_DIR = "./qlora-llama3-ko-8b"
MAX_SEQ_LENGTH = 2048
RANK = 16
ALPHA = 32

# ── 2. 모델 로드 (NF4 QLoRA) ─────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,           # 4090 자동 감지 → BF16
    load_in_4bit=True,
)

# ── 3. LoRA 어댑터 적용 ──────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r=RANK,
    lora_alpha=ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

model.print_trainable_parameters()

# ── 4. 데이터셋 ──────────────────────────────────────────────────
dataset = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
dataset = dataset.select(range(10000))   # 1만 건

PROMPT_TEMPLATE = """아래는 작업을 설명하는 지시사항입니다. 요청을 적절히 완료하는 응답을 작성하세요.

### 지시사항:
{}

### 응답:
{}"""

EOS_TOKEN = tokenizer.eos_token

def format_prompt(examples):
    instructions = examples["instruction"]
    outputs = examples["output"]
    texts = []
    for inst, out in zip(instructions, outputs):
        text = PROMPT_TEMPLATE.format(inst, out) + EOS_TOKEN
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(format_prompt, batched=True)

# ── 5. 학습 설정 ─────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,                    # 예상 3~4시간 (RTX 4090)
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,         # 유효 배치 = 16
    learning_rate=2e-4,
    warmup_steps=100,
    lr_scheduler_type="cosine",
    bf16=True,
    logging_steps=20,
    save_steps=500,
    save_total_limit=2,
    report_to="none",
    optim="adamw_8bit",                    # 8-bit Adam (메모리 절감)
)

# ── 6. SFTTrainer ────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    args=training_args,
)

# ── 7. 학습 시작 ─────────────────────────────────────────────────
trainer_stats = trainer.train()
print(f"학습 완료: {trainer_stats.metrics}")

# ── 8. 저장 ─────────────────────────────────────────────────────
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
