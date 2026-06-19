from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import prepare_model_for_kbit_training

MODEL_ID = "meta-llama/Meta-Llama-3-8B"

# 4비트 양자화 모델 로드
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)

# k-bit 학습 준비
# 이 함수가 하는 일:
#   1. LayerNorm을 FP32로 업캐스트 (수치 안정성)
#   2. 마지막 선형 레이어(lm_head)를 FP32로 유지
#   3. gradient checkpointing 활성화
model = prepare_model_for_kbit_training(model)

# 토크나이저
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token
