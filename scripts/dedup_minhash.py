"""MinHash 기반 중복 제거."""
from datasketch import MinHash, MinHashLSH
import json


def text_to_shingles(text: str, k: int = 5) -> set[str]:
    """텍스트를 k-gram 집합으로 변환."""
    # 공백 제거 후 n-gram 생성
    text = text.replace(" ", "")
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def create_minhash(shingles: set[str], num_perm: int = 128) -> MinHash:
    """MinHash 서명 생성."""
    m = MinHash(num_perm=num_perm)
    for s in shingles:
        m.update(s.encode("utf-8"))
    return m


def deduplicate_dataset(
    data: list[dict],
    threshold: float = 0.8,
    num_perm: int = 128,
) -> list[dict]:
    """MinHash LSH로 중복 제거."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    unique_data = []

    for idx, sample in enumerate(data):
        text = sample.get("instruction", "") + " " + sample.get("output", "")
        shingles = text_to_shingles(text)

        if len(shingles) < 5:
            unique_data.append(sample)
            continue

        m = create_minhash(shingles, num_perm)
        key = str(idx)

        # 이미 유사한 문서가 있으면 건너뜀
        result = lsh.query(m)
        if not result:
            lsh.insert(key, m)
            unique_data.append(sample)

    print(f"원본: {len(data)}건 → 중복 제거 후: {len(unique_data)}건")
    return unique_data


if __name__ == "__main__":
    with open("dataset.json", encoding="utf-8") as f:
        data = json.load(f)

    deduped = deduplicate_dataset(data, threshold=0.8)

    with open("dataset_deduped.json", "w", encoding="utf-8") as f:
        json.dump(deduped, f, ensure_ascii=False, indent=2)
