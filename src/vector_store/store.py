from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.schemas import Chunk, RetrievedPassage
from src.vector_store.bm25 import BM25Index
from src.vector_store.faiss_store import FaissIndex, load_index
from src.vector_store.fusion import fuse_chunks, to_retrieved


class LangIndex:
    def __init__(self, language: str, faiss: FaissIndex):
        self.language = language
        self.faiss = faiss
        self.bm25 = BM25Index(faiss.chunks())
        # warm flag
        self._warmed = False

    def search(
        self,
        query_vec: np.ndarray,
        query: str,
        top_k: int,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.6,
        boost_selected: float = 0.5,
    ) -> list[RetrievedPassage]:
        dense = self.faiss.search(query_vec, top_k * 2)
        sparse = self.bm25.search(query, top_k * 2)

        def boost(pairs: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
            return [(c, s + (boost_selected if c.is_selected else 0.0)) for c, s in pairs]

        fused = fuse_chunks(
            boost(dense),
            boost(sparse),
            top_k,
            weights=[dense_weight, sparse_weight],
        )
        return to_retrieved(fused, self.language)

    def search_with_scores(
        self,
        query_vec: np.ndarray,
        query: str,
        top_k: int,
        dense_weight: float = 1.0,
        sparse_weight: float = 0.6,
        boost_selected: float = 0.5,
    ) -> tuple[list[RetrievedPassage], float]:
        """Like search but also returns raw top1 dense cosine without extra FAISS call."""
        dense = self.faiss.search(query_vec, top_k * 2)
        top1 = dense[0][1] if dense else 0.0
        sparse = self.bm25.search(query, top_k * 2)

        def boost(pairs: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
            return [(c, s + (boost_selected if c.is_selected else 0.0)) for c, s in pairs]

        fused = fuse_chunks(boost(dense), boost(sparse), top_k, weights=[dense_weight, sparse_weight])
        return to_retrieved(fused, self.language), top1

    def top_dense_score(self, query_vec: np.ndarray) -> float:
        dense = self.faiss.search(query_vec, 1)
        return dense[0][1] if dense else 0.0

    def warmup(self, dim: int = 384) -> None:
        if self._warmed or self.faiss.size == 0:
            return
        import numpy as np

        q = np.random.randn(dim).astype("float32")
        q /= max(1e-9, float((q**2).sum() ** 0.5))
        try:
            self.faiss.search(q, 1)
            self.bm25.search("warmup", 1)
        except Exception:
            pass
        self._warmed = True


class IndexStore:
    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir
        self._langs: dict[str, LangIndex] = {}

    def add(self, language: str, faiss: FaissIndex) -> None:
        self._langs[language] = LangIndex(language, faiss)

    def languages(self) -> list[str]:
        return list(self._langs.keys())

    def get(self, language: str) -> LangIndex | None:
        return self._langs.get(language)

    def search(
        self,
        language: str,
        query_vec: np.ndarray,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedPassage]:
        lang = self.get(language)
        if lang is None:
            return []
        return lang.search(query_vec, query, top_k)

    def warmup(self) -> None:
        for lang in self._langs.values():
            # infer dim from faiss index
            try:
                dim = lang.faiss.index.d if lang.faiss.index else 384  # type: ignore
            except Exception:
                dim = 384
            lang.warmup(dim=dim)

    def load(self, index_dir: Path) -> None:
        for lang_dir in sorted(index_dir.iterdir()):
            if not lang_dir.is_dir():
                continue
            marker = lang_dir / "index.faiss"
            if not marker.exists():
                continue
            faiss_idx = load_index(marker)
            self.add(lang_dir.name, faiss_idx)
        # warm indexes after load for fastest first query
        try:
            self.warmup()
        except Exception:
            pass

    @property
    def total_chunks(self) -> int:
        return sum(v.faiss.size for v in self._langs.values())
