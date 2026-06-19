from datasets import load_dataset

# Hugging Face Hub에서 바로 로드
dataset = load_dataset("beomi/KoAlpaca-v1.1a")

# 샘플 확인
sample = dataset["train"][0]
print(sample["instruction"])  # "다음 날씨 관련 속담을 한국어로 설명하세요."
print(sample["output"])       # "봄비는 잠비라는 속담이 있습니다..."
