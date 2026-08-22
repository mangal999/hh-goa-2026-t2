from __future__ import annotations

from src.models.schemas import RetrievedPassage


def _key(item: object) -> object:
    return getattr(item, "chunk_id", None) or id(item)


def rrf_fuse(
    ranked_lists: list[list[tuple[object, float]]],
    top_k: int,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[object, float]]:
    if not ranked_lists:
        return []
    weights = weights or [1.0] * len(ranked_lists)
    scores: dict[object, float] = {}
    items: dict[object, object] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank, (item, _score) in enumerate(ranked):
            key = _key(item)
            items[key] = item
            scores[key] = scores.get(key, 0.0) + weight / (k + rank + 1)
    ranked_keys = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [(items[k], score) for k, score in ranked_keys]


def fuse_chunks(
    dense: list[tuple[object, float]],
    sparse: list[tuple[object, float]],
    top_k: int,
    weights: list[float] | None = None,
) -> list[tuple[object, float]]:
    return rrf_fuse([dense, sparse], top_k, weights=weights)


def to_retrieved(pairs: list[tuple[object, float]], language: str) -> list[RetrievedPassage]:
    results: list[RetrievedPassage] = []
    for rank, (item, score) in enumerate(pairs):
        results.append(
            RetrievedPassage(
                chunk_id=getattr(item, "chunk_id", ""),
                passage_id=getattr(item, "passage_id", ""),
                text=getattr(item, "text", ""),
                score=float(score),
                rank=rank,
                language=language,
            )
        )
    return results
