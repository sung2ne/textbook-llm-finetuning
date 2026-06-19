"""데이터 오염 탐지 스크립트."""
import json
from collections import Counter


def get_ngrams(text: str, n: int = 13) -> set[tuple]:
    """텍스트에서 n-gram 집합 추출."""
    tokens = text.lower().split()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_contamination_ngram(
    train_data: list[dict],
    eval_data: list[dict],
    threshold: float = 0.8,
    n: int = 13,
) -> list[dict]:
    """n-gram 기반 오염 탐지."""
    # 평가셋 n-gram 집합 구축
    eval_ngrams_list = []
    for sample in eval_data:
        text = sample.get("question", sample.get("instruction", ""))
        eval_ngrams_list.append(get_ngrams(text, n))

    contaminated = []
    for idx, train_sample in enumerate(train_data):
        train_text = (
            train_sample.get("instruction", "")
            + " "
            + train_sample.get("output", "")
        )
        train_ngrams = get_ngrams(train_text, n)

        for eval_idx, eval_ngrams in enumerate(eval_ngrams_list):
            if not eval_ngrams:
                continue
            overlap = len(train_ngrams & eval_ngrams) / len(eval_ngrams)
            if overlap >= threshold:
                contaminated.append(
                    {
                        "train_idx": idx,
                        "eval_idx": eval_idx,
                        "overlap_ratio": overlap,
                        "train_text": train_text[:200],
                    }
                )

    return contaminated


def check_contamination_embedding(
    train_data: list[dict],
    eval_data: list[dict],
    threshold: float = 0.95,
) -> list[dict]:
    """임베딩 기반 오염 탐지 (더 정밀)."""
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    train_texts = [s.get("instruction", "") for s in train_data]
    eval_texts = [s.get("question", s.get("instruction", "")) for s in eval_data]

    print("학습 데이터 임베딩 계산 중...")
    train_embs = model.encode(train_texts, normalize_embeddings=True, batch_size=256)

    print("평가셋 임베딩 계산 중...")
    eval_embs = model.encode(eval_texts, normalize_embeddings=True, batch_size=256)

    contaminated = []
    # 배치 단위 유사도 계산
    batch_size = 1000
    for i in range(0, len(train_embs), batch_size):
        batch = train_embs[i : i + batch_size]
        sims = batch @ eval_embs.T  # (batch, eval_size)
        high_sim = np.where(sims > threshold)
        for local_idx, eval_idx in zip(high_sim[0], high_sim[1]):
            train_idx = i + local_idx
            contaminated.append(
                {
                    "train_idx": int(train_idx),
                    "eval_idx": int(eval_idx),
                    "similarity": float(sims[local_idx, eval_idx]),
                }
            )

    return contaminated


if __name__ == "__main__":
    with open("train_dataset.json", encoding="utf-8") as f:
        train_data = json.load(f)

    # KoBEST 예시 (실제로는 datasets 라이브러리로 로드)
    with open("kobest_eval.json", encoding="utf-8") as f:
        eval_data = json.load(f)

    # 1단계: n-gram 기반 (빠름)
    ngram_contaminated = check_contamination_ngram(train_data, eval_data)
    print(f"n-gram 오염 의심: {len(ngram_contaminated)}건")

    if ngram_contaminated:
        with open("contamination_report.json", "w", encoding="utf-8") as f:
            json.dump(ngram_contaminated, f, ensure_ascii=False, indent=2)
