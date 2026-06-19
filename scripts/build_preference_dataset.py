import json
from openai import OpenAI

client = OpenAI()

JUDGE_PROMPT = """다음 두 응답 중 어느 것이 더 도움이 되고 정확한지 평가하세요.
응답 A: {response_a}
응답 B: {response_b}
'A' 또는 'B'만 출력하세요."""

def judge_pair(prompt: str, response_a: str, response_b: str) -> str:
    """GPT-4o를 judge로 사용하여 두 응답 중 선호 응답을 결정합니다."""
    result = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": JUDGE_PROMPT.format(
                response_a=response_a, response_b=response_b
            )}
        ],
        max_tokens=1,
        temperature=0.0,
    )
    return result.choices[0].message.content.strip()

def build_preference_sample(prompt: str, responses: list[str]) -> dict | None:
    """여러 응답에서 chosen/rejected 쌍을 구성합니다."""
    if len(responses) < 2:
        return None

    winner = judge_pair(prompt, responses[0], responses[1])
    if winner == "A":
        chosen, rejected = responses[0], responses[1]
    else:
        chosen, rejected = responses[1], responses[0]

    return {
        "prompt": prompt,
        "chosen": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": chosen},
        ],
        "rejected": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": rejected},
        ],
    }
