"""한국어 데이터셋 자체 큐레이션 파이프라인."""
import re
import json
from typing import Any


def normalize_korean(text: str) -> str:
    """한국어 텍스트 정규화."""
    # 연속된 공백 제거
    text = re.sub(r"\s+", " ", text).strip()
    # 불필요한 HTML 태그 제거
    text = re.sub(r"<[^>]+>", "", text)
    # 전각 문자를 반각으로
    text = text.replace("　", " ").replace("，", ",")
    return text


def check_korean_quality(sample: dict[str, Any]) -> bool:
    """품질 기준 통과 여부 확인."""
    instruction = sample.get("instruction", "")
    output = sample.get("output", "")

    # 최소 길이 검사
    if len(instruction) < 10 or len(output) < 20:
        return False

    # 한국어 비율 검사 (유니코드 한글 범위)
    korean_chars = sum(1 for c in output if "가" <= c <= "힣")
    if len(output) > 0 and korean_chars / len(output) < 0.3:
        return False

    # 존댓말 일관성: 출력이 합쇼체 또는 해요체 중 하나여야 함
    formal_endings = ["습니다", "입니다", "합니다"]
    informal_endings = ["해요", "예요", "이에요"]
    has_formal = any(e in output for e in formal_endings)
    has_informal = any(e in output for e in informal_endings)

    # 두 스타일이 혼재하면 제외
    if has_formal and has_informal:
        return False

    return True


def curate_dataset(raw_data: list[dict], output_path: str) -> None:
    """데이터셋 큐레이션 실행."""
    curated = []
    rejected = 0

    for sample in raw_data:
        # 정규화
        sample["instruction"] = normalize_korean(sample.get("instruction", ""))
        sample["output"] = normalize_korean(sample.get("output", ""))

        # 품질 필터링
        if check_korean_quality(sample):
            curated.append(sample)
        else:
            rejected += 1

    print(f"통과: {len(curated)}건 / 제외: {rejected}건")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(curated, f, ensure_ascii=False, indent=2)
