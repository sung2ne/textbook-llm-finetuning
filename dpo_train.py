import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

# ── 모델 및 토크나이저 로드 ──────────────────────────────────────────────────
MODEL_NAME = "your-sft-model"  # SFT 체크포인트 경로 또는 HF 모델 ID

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"  # DPO는 left padding 권장

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)

# ── LoRA 설정 ────────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

# ── 선호 데이터셋 로드 ────────────────────────────────────────────────────────
dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
eval_dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")

# ── DPO 학습 설정 ────────────────────────────────────────────────────────────
dpo_config = DPOConfig(
    output_dir="./dpo_output",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,   # 실효 배치 = 16
    learning_rate=5e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    beta=0.1,                         # KL 패널티 계수
    max_length=1024,
    max_prompt_length=512,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=200,
    report_to="wandb",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,         # LoRA 사용 시 ref_model=None이면 자동으로 병합 전 모델을 참조
    args=dpo_config,
    train_dataset=dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,  # TRL 0.13+: tokenizer= 대신 processing_class= 사용
)
# TRL 0.12 이하에서는 tokenizer=tokenizer 로 작성합니다.

trainer.train()
trainer.save_model("./dpo_final")
