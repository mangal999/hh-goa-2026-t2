from __future__ import annotations

from pathlib import Path

import numpy as np

from src.chunking.strategies import chunk_passage
from src.config import ChunkConfig
from src.data.normalize import dedupe_passage_records
from src.embed.embedder import Embedder
from src.models.schemas import Chunk, PassageRecord
from src.vector_store.faiss_store import save_index


def build_corpus(
    docs, target_lang: str, source_lang: str, max_passages: int
) -> list[PassageRecord]:
    records: list[PassageRecord] = []
    for doc in docs:
        for p in doc.passages:
            if target_lang == "en":
                text, lang = p.eng_text, "en"
            else:
                text, lang = p.text, target_lang
            if not text:
                continue
            records.append(p.model_copy(update={"text": text, "eng_text": "", "language": lang}))

    selected = [p for p in records if p.is_selected]
    others = [p for p in records if not p.is_selected]
    chosen = selected + others
    if len(chosen) > max_passages:
        chosen = chosen[:max_passages]
    return dedupe_passage_records(chosen)


def chunk_all(
    passages: list[PassageRecord],
    config: ChunkConfig,
    strategies: list[str],
    embedder: Embedder | None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in passages:
        for c in chunk_passage(p, config, embedder=embedder if "semantic" in strategies else None):
            if c.strategy in strategies:
                chunks.append(c)
    return chunks


def embed_all(embedder: Embedder, texts: list[str], batch: int) -> np.ndarray:
    vecs: list[np.ndarray] = []
    for i in range(0, len(texts), batch):
        vecs.append(embedder.encode(texts[i : i + batch]))
    return np.concatenate(vecs, axis=0).astype(np.float32)


def build_language_index(
    docs,
    target_lang: str,
    source_lang: str,
    strategies: list[str],
    embedder: Embedder,
    config: ChunkConfig,
    max_passages: int,
    embed_batch: int,
) -> tuple[list[Chunk], np.ndarray]:
    corpus = build_corpus(docs, target_lang, source_lang, max_passages)
    chunks = chunk_all(corpus, config, strategies, embedder)
    vectors = embed_all(embedder, [c.text for c in chunks], embed_batch)
    return chunks, vectors


def save_language_index(out_dir: Path, language: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
    out = out_dir / language / "index"
    save_index(out, chunks, vectors)
