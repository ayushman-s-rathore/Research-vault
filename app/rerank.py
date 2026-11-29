from functools import lru_cache
from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",
                        device="cpu")

def rerank(query: str, candidates: list, top_k: int = 5):
    if not candidates:
        return []
    model = get_reranker()
    pairs = [
        [query, item["document"].page_content]
        for item in candidates
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return [
        {
            "document": item["document"],
            "score": float(score)
        }
        for item, score in ranked[:top_k]
    ]