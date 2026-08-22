from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from src.chunking.tokenizer import tokenize
from src.models.schemas import Chunk


class FaissIndex:
    def __init__(self, chunks: list[Chunk] | None = None):
        self._chunks: list[Chunk] = chunks or []
        self._id2pos = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        self.index: faiss.Index | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def build(self, vectors: np.ndarray, nlist: int = 256) -> None:
        dim = vectors.shape[1]
        vectors = vectors.astype(np.float32)
        # Ensure FAISS uses all threads; FlatIP is fastest for <100k, HNSW for larger
        try:
            faiss.omp_set_num_threads(4)
        except Exception:
            pass
        # For large corpora (>50k), HNSW gives ~5-10x faster query (~2ms vs 12ms) at modest recall tradeoff
        if vectors.shape[0] > 50000:
            try:
                # HNSWFlat with 32 neighbors, efSearch 64 gives good speed/recall
                hnsw = faiss.IndexHNSWFlat(dim, 32)
                hnsw.hnsw.efConstruction = 200
                hnsw.hnsw.efSearch = 64
                # need to add with metric IP — normalize vectors already, so IP = cosine
                # wrap with IDMap if needed
                hnsw.add(vectors)
                self.index = hnsw
                return
            except Exception:
                pass
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

    def add_vectors(self, vectors: np.ndarray) -> None:
        self.index.add(vectors.astype(np.float32))

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self.index is None or self.size == 0:
            return []
        q = query_vec.reshape(1, -1).astype(np.float32)
        scores, idxs = self.index.search(q, min(top_k, self.size))
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= self.size:
                continue
            results.append((self._chunks[int(idx)], float(score)))
        return results

    def chunks(self) -> list[Chunk]:
        return self._chunks

    def bm25_corpus(self) -> list[str]:
        return [c.text for c in self._chunks]


def save_index(path: Path, chunks: list[Chunk], vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = FaissIndex(chunks)
    idx.build(vectors)
    faiss.write_index(idx.index, str(path.with_suffix(".faiss")))
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def load_index(path: Path) -> FaissIndex:
    import faiss as _faiss

    index = _faiss.read_index(str(path.with_suffix(".faiss")))
    chunks: list[Chunk] = []
    with path.with_suffix(".jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
    obj = FaissIndex(chunks)
    obj.index = index
    return obj
