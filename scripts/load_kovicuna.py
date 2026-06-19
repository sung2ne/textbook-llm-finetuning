from datasets import load_dataset

dataset = load_dataset("junelee/ko_vicuna_7b")
sample = dataset["train"][0]

# conversations 배열로 구성
for turn in sample["conversations"]:
    print(f"[{turn['from']}] {turn['value'][:50]}...")
