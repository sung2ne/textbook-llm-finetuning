"""Magpie 방식 합성 데이터 생성."""
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import json

model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)


def generate_instruction(system_prompt: str = "") -> str:
    """Magpie 방식으로 지시문 생성."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    # user 턴까지만 추가 (내용 없이)
    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    # user 역할 시작 토큰만 추가
    chat_text += "<|start_header_id|>user<|end_header_id|>\n\n"

    inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated.strip()
