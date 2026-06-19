from transformers import pipeline

generator = pipeline("text-generation", model="Qwen/Qwen2.5-7B-Instruct")

prompts = [
    "파이썬에서 리스트 컴프리헨션을 사용하는 이유를 설명하세요.",
    "대규모 언어 모델의 할루시네이션을 줄이는 방법은 무엇인가요?",
]

pairs = []
for prompt in prompts:
    high_q = generator(prompt, max_new_tokens=256, temperature=0.1, do_sample=True)[0]["generated_text"]
    low_q  = generator(prompt, max_new_tokens=256, temperature=1.5, do_sample=True)[0]["generated_text"]
    pairs.append({
        "prompt": prompt,
        "chosen": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": high_q},
        ],
        "rejected": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": low_q},
        ],
    })
