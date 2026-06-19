"""GPT-4 API를 사용한 합성 데이터 생성."""
import json
import time
from openai import OpenAI

client = OpenAI()

SYSTEM_PROMPT = """당신은 고품질 한국어 교육 데이터셋을 생성하는 전문가입니다.
다음 원칙을 반드시 따릅니다.
1. 응답은 사실적이고 정확해야 합니다.
2. 해롭거나 편향된 내용을 포함하지 않습니다.
3. 합쇼체(~합니다, ~입니다)로 작성합니다.
4. 지시에 충실하게 응답합니다."""

GENERATION_PROMPT = """다음 예시 8개를 참고해서, 비슷하지만 다른 새로운 지시-응답 쌍 5개를 JSON 배열로 생성하세요.
각 항목은 {{"instruction": "...", "output": "..."}} 형식입니다.

예시:
{examples}

새로운 지시-응답 쌍 (JSON 배열만 출력):"""


def generate_batch(
    seed_examples: list[dict],
    n_seeds: int = 8,
    n_generate: int = 5,
) -> list[dict]:
    """시드 예제에서 합성 데이터 생성."""
    import random

    selected = random.sample(seed_examples, min(n_seeds, len(seed_examples)))
    examples_text = json.dumps(selected, ensure_ascii=False, indent=2)

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # 비용 절감: gpt-4o-mini 사용
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": GENERATION_PROMPT.format(examples=examples_text),
            },
        ],
        temperature=0.8,
        max_tokens=2048,
    )

    content = response.choices[0].message.content
    # JSON 배열 파싱
    start = content.find("[")
    end = content.rfind("]") + 1
    if start == -1 or end == 0:
        return []

    try:
        return json.loads(content[start:end])
    except json.JSONDecodeError:
        return []


def generate_dataset(
    seed_path: str,
    output_path: str,
    target_count: int = 1000,
) -> None:
    """전체 합성 데이터셋 생성."""
    with open(seed_path, encoding="utf-8") as f:
        seeds = json.load(f)

    generated = []
    batch_count = 0

    while len(generated) < target_count:
        batch = generate_batch(seeds)
        generated.extend(batch)
        batch_count += 1
        print(f"배치 {batch_count}: {len(generated)}건 생성")
        time.sleep(1)  # API rate limit 방지

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(generated[:target_count], f, ensure_ascii=False, indent=2)

    print(f"완료: {output_path}")
