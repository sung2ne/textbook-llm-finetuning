"""임베딩 기반 의미적 중복 제거."""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def semdedup(
    data: list[dict],
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    threshold: float = 0.95,
    batch_size: int = 256,
) -> list[dict]:
    """의미적 중복 제거."""
    model = SentenceTransformer(model_name)

    texts = [s.get("instruction", "") for s in data]
    print(f"임베딩 계산 중... ({len(texts)}건)")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # 그리디 방식으로 중복 제거
    keep = [True] * len(data)
    for i in range(len(data)):
        if not keep[i]:
            continue
        # 이미 제거된 항목과 자기 자신 제외하고 유사도 계산
        sims = embeddings[i] @ embeddings[i + 1 :].T
        duplicates = np.where(sims > threshold)[0]
        for dup_offset in duplicates:
            keep[i + 1 + dup_offset] = False

    unique_data = [s for s, k in zip(data, keep) if k]
    print(f"원본: {len(data)}건 → 의미적 중복 제거 후: {len(unique_data)}건")
    return unique_data
