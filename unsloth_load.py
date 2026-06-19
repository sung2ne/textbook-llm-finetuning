from unsloth import FastLanguageModel

MODEL_ID = "unsloth/Meta-Llama-3.1-8B"
MAX_SEQ_LENGTH = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,           # None이면 자동 감지 (4090 → BF16)
    load_in_4bit=True,    # NF4 QLoRA
)

# LoRA 적용
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0,       # Unsloth 최적화를 위해 0 권장
    bias="none",
    use_gradient_checkpointing="unsloth",  # Unsloth 전용 GC
    use_rslora=False,
)
