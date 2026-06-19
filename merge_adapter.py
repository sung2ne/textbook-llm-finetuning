import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "meta-llama/Meta-Llama-3-8B"
ADAPTER_PATH = "./lora-llama3-8b-final"
OUTPUT_PATH = "./merged-llama3-8b"

# 베이스 모델 로드
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="cpu",              # 머지는 CPU에서 해도 무방
)

# 어댑터 로드 및 병합
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model = model.merge_and_unload()  # W' = W + BA 실행

# 저장
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model.save_pretrained(OUTPUT_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)

print(f"병합 완료: {OUTPUT_PATH}")
