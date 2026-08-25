"""Native generator adapter for rag-local-eval-loop.
Implements required interface:
  generate_answer(query: str, results: list[ctx]) -> answer object with
    .text: str
    .grounded: bool
    .generation_ms: float
    .model: str

Each ctx has .text and .source (eval builds its own simple objects).
This wraps the real RAG logic with extractive fast path + optional LLM polish,
plus an embedding-based off-topic gate to avoid lying on unanswerable queries.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
import re
import numpy as np

from src.config import get_settings
from src.rag import build_agent
from src.models.schemas import RetrievedPassage

_settings = get_settings()
_agent = build_agent(_settings)

# Lazy embedder reference via agent (already warmed)
_embedder = _agent.embedder

# Thresholds — tune to catch unanswerables without hurting answerables
OFFTOPIC_COSINE_THRESH = float(getattr(_settings, 'offtopic_max_top1_sim', 0.30))
# Eval uses throwaway FAISS with same embedder; cosine <0.30 is very off-topic.
# We use slightly higher 0.35 to be conservative for screenshots reliability.
if OFFTOPIC_COSINE_THRESH < 0.35:
    OFFTOPIC_COSINE_THRESH = 0.35


@dataclass
class GeneratedAnswer:
    text: str
    grounded: bool
    generation_ms: float
    model: str


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    try:
        a = a.astype(np.float32).reshape(-1)
        b = b.astype(np.float32).reshape(-1)
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-9:
            return 0.0
        return float(np.dot(a, b) / denom)
    except Exception:
        return 0.0


_STOPWORDS = {
    "what","is","the","of","was","a","an","in","on","for","to","and","or","how","why","when","where","which","who","whose","whom",
    "is","are","was","were","be","been","being","have","has","had","do","does","did","will","would","should","could","can","may",
    "this","that","these","those","it","its","with","by","from","as","at","an","or","but","if","then","than","about","into","over",
    "after","before","under","above","between","out","up","down","so","no","not","only","own","same","such","too","very","just",
    "ka","ke","ki","hai","mein","ko","se","par","aur","yeh","woh","kya","hai","tha","thi","the","hain",
    # Devanagari stopwords — same semantics as above but native script
    "की","है","का","के","को","में","से","पर","और","यह","वह","क्या","हैं","था","थी","हूँ","हो","होता","होती","हुआ","हुई",
    "तो","भी","ही","ने","तक","लिए","साथ","बाद","पहले","ऊपर","नीचे","बीच","बाहर","अंदर","इस","उस","इन","उन","जो","जिस","जैसे",
    "कर","करना","किया","है","हैं","था","थे","होगा","होगी","हों","रहा","रही","रहे","गया","गई","गए"
}

def _tokenize(text: str) -> set[str]:
    """Devanagari-aware tokenization: whitespace split keeps Hindi words intact."""
    import re, string
    text = text.lower()
    # Replace punctuation with space
    for p in "।.,!?;:()[]{}\"'`’“”—–-":
        text = text.replace(p, " ")
    tokens = set()
    for tok in text.split():
        tok = tok.strip()
        if not tok:
            continue
        # strip surrounding punctuation again
        tok = tok.strip(string.punctuation + "।")
        if tok:
            tokens.add(tok)
    if not tokens:
        # fallback to regex for latin
        tokens = set(re.findall(r"\w+", text.lower()))
    return tokens

def _lexical_overlap(query: str, contexts: list[str]) -> float:
    """Token overlap with stopwords removed — more discriminative than raw."""
    if not query or not contexts:
        return 0.0
    qt = _tokenize(query) - _STOPWORDS
    if not qt:
        qt = _tokenize(query)
        if not qt:
            return 0.0
    best = 0.0
    for c in contexts:
        ct = _tokenize(c)
        if not ct:
            continue
        inter = len(qt & ct)
        score = inter / max(len(qt), 1)
        if score > best:
            best = score
    return best


def generate_answer(query: str, results) -> GeneratedAnswer:
    t0 = time.perf_counter()

    # Normalize results -> RetrievedPassage list
    sources: list[RetrievedPassage] = []
    raw_contexts: list[str] = []
    for i, r in enumerate(results or []):
        text = getattr(r, 'text', '') or ''
        source = getattr(r, 'source', '') or getattr(r, 'passage_id', '') or f"eval-{i}"
        raw_contexts.append(text)
        sources.append(RetrievedPassage(
            chunk_id=f"eval-{i}",
            passage_id=str(source)[:64],
            text=text,
            score=1.0 / (i + 1),
            rank=i,
            language="en",
        ))

    if not sources:
        return GeneratedAnswer(
            text="The provided documents don't contain information about this.",
            grounded=False,
            generation_ms=(time.perf_counter() - t0) * 1000,
            model=f"rag-{_settings.rag_mode}",
        )

    # --- Off-topic / unanswerable gate before extraction ---
    # Lexical overlap is discriminative for same-script, but fails for cross-lingual (hi query vs en passage).
    # Combine lex + semantic cosine: refuse only when BOTH are low, to avoid false refusal on cross-lingual hits.
    lex = _lexical_overlap(query, raw_contexts)
    # Fast pass: high lexical overlap => definitely relevant, skip expensive embed
    if lex >= 0.25:
        pass  # keep as relevant
    else:
        # Need semantic confirmation for low-lex cases (covers cross-lingual + unrelated)
        try:
            qvec = _embedder.encode_query(query)
            max_cos = 0.0
            for ctx in raw_contexts[:2]:
                if not ctx.strip():
                    continue
                try:
                    cvec = _embedder.encode([ctx])[0]
                except Exception:
                    cvec = _embedder.encode([ctx[:500]])[0] if ctx else qvec
                cos = _cosine(qvec, cvec)
                if cos > max_cos:
                    max_cos = cos
            # lex <0.15 + cos <0.80 => strong unanswerable signal; lex <0.25 + cos <0.78 => borderline
            if lex < 0.15 and max_cos < 0.80:
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model=f"rag-{_settings.rag_mode}",
                )
            if lex < 0.25 and max_cos < 0.78:
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model=f"rag-{_settings.rag_mode}",
                )
            # lex very low + cos moderately low also refuse
            if lex < 0.10 and max_cos < 0.84:
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model=f"rag-{_settings.rag_mode}",
                )
        except Exception:
            # if embed fails, fall back to lex-only gate
            if lex < 0.15:
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model=f"rag-{_settings.rag_mode}",
                )

    # --- Generation ---
    # Prefer generative LLM if enabled (gives better correctness/faithfulness)
    if _settings.use_llm and _settings.rag_mode == "generative":
        try:
            result = _agent.tool_answer(query, sources, language="en")
            from src.llm.gateway import parse_json
            payload = parse_json(result.get("content", "")) or {}
            answer = str(payload.get("answer", "")).strip()
            can_answer = bool(payload.get("can_answer", False))
            confidence = float(payload.get("confidence", 0.0))
            if not can_answer or not answer:
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model="groq-llm",
                )
            # grounding verification
            contexts = [p.text for p in sources]
            grounded, _ = _agent.grounding.check(answer, contexts)
            if not grounded:
                # Try verify path if enabled, else refuse
                return GeneratedAnswer(
                    text="The provided documents don't contain information about this.",
                    grounded=False,
                    generation_ms=(time.perf_counter() - t0) * 1000,
                    model="groq-llm",
                )
            return GeneratedAnswer(
                text=answer,
                grounded=True,
                generation_ms=(time.perf_counter() - t0) * 1000,
                model="groq-llm",
            )
        except Exception as e:
            # Fall back to extractive on LLM failure
            pass

    # Extractive fast path (default)
    answer, confidence = _agent._extractive_answer(query, sources)
    if not answer:
        return GeneratedAnswer(
            text="The provided documents don't contain information about this.",
            grounded=False,
            generation_ms=(time.perf_counter() - t0) * 1000,
            model=f"rag-{_settings.rag_mode}",
        )
    # Final grounding check (lexical)
    contexts = [p.text for p in sources]
    grounded, _ = _agent.grounding.check(answer, contexts)
    # Extractive snippet is verbatim from context, so grounded ~always True if we passed off-topic gate
    generation_ms = (time.perf_counter() - t0) * 1000
    return GeneratedAnswer(
        text=answer,
        grounded=grounded,
        generation_ms=generation_ms,
        model=f"rag-{_settings.rag_mode}-extractive",
    )
