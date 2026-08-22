from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from src.chunking.tokenizer import split_sentences, tokenize, word_count
from src.config import ChunkConfig
from src.models.schemas import Chunk, PassageRecord

if TYPE_CHECKING:
    from src.embed.embedder import Embedder


def _build_chunks(
    passage: PassageRecord,
    pieces: list[str],
    strategy: str,
    doc_level: bool = False,
    chunk_prefix: str = "",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, piece in enumerate(pieces):
        if not piece.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{passage.passage_id}::{strategy}::{chunk_prefix}{i}",
                passage_id=passage.passage_id,
                text=piece.strip(),
                language=passage.language,
                is_selected=passage.is_selected,
                url=passage.url,
                title=passage.title,
                strategy=strategy,
                doc_level=doc_level,
            )
        )
    return chunks


def fixed_overlap(text: str, token_size: int, overlap: int) -> list[str]:
    tokens = tokenize(text)
    if not tokens:
        return []
    if len(tokens) <= token_size:
        return [text.strip()]
    step = max(1, token_size - overlap)
    pieces = [" ".join(tokens[i : i + token_size]) for i in range(0, len(tokens), step)]
    return [p for p in pieces if p.strip()]


def recursive_split(text: str, min_tokens: int, token_size: int, overlap: int) -> list[str]:
    sentences = split_sentences(text)
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for sent in sentences:
        n = word_count(sent)
        if n >= token_size:
            if current:
                pieces.append(" ".join(current))
                current, current_len = [], 0
            pieces.extend(fixed_overlap(sent, token_size, overlap))
            continue
        if current_len + n > token_size and current:
            pieces.append(" ".join(current))
            tail = current[-overlap:] if overlap else []
            current = list(tail)
            current_len = word_count(" ".join(tail))
        current.append(sent)
        current_len += n
    if current:
        pieces.append(" ".join(current))
    return [p for p in pieces if word_count(p) >= min_tokens or len(pieces) == 1]


def semantic_split(
    embedder: "Embedder", text: str, min_tokens: int, sim_threshold: float
) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return [text.strip()] if text.strip() else []

    groups: list[list[str]] = []
    current = [sentences[0]]
    current_emb = embedder.encode([sentences[0]])[0]

    for sent in sentences[1:]:
        sent_emb = embedder.encode([sent])[0]
        sim = float(current_emb @ sent_emb)
        if sim >= sim_threshold or word_count(" ".join(current)) < min_tokens:
            current.append(sent)
            total = len(current)
            current_emb = current_emb * (total - 1) / total + sent_emb / total
        else:
            groups.append(current)
            current = [sent]
            current_emb = sent_emb
    if current:
        groups.append(current)

    return [" ".join(g) for g in groups if " ".join(g).strip()]


def chunk_passage(
    passage: PassageRecord,
    config: ChunkConfig,
    embedder: Optional["Embedder"] = None,
) -> list[Chunk]:
    if not passage.text:
        return []

    out: list[Chunk] = []

    pieces = fixed_overlap(passage.text, config.fixed_token_size, config.fixed_overlap)
    out.extend(_build_chunks(passage, pieces, "fixed", chunk_prefix="f"))

    pieces = recursive_split(
        passage.text, config.recursive_min_tokens, config.fixed_token_size, config.fixed_overlap
    )
    out.extend(_build_chunks(passage, pieces, "recursive", chunk_prefix="r"))

    if embedder is not None:
        pieces = semantic_split(passage.text, config.semantic_min_tokens, config.semantic_sim_threshold)
        out.extend(_build_chunks(passage, pieces, "semantic", chunk_prefix="s"))

    out.extend(_build_chunks(passage, [passage.text], "doc", doc_level=True, chunk_prefix="d"))

    return out
