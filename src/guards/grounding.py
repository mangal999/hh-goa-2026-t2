from __future__ import annotations

import re
from typing import Optional

from src.chunking.tokenizer import tokenize

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def lexical_overlap(answer: str, contexts: list[str]) -> float:
    answer_tokens = set(_WORD_RE.findall(answer.lower()))
    if not answer_tokens:
        return 1.0
    context_tokens: set[str] = set()
    for ctx in contexts:
        context_tokens.update(_WORD_RE.findall(ctx.lower()))
    overlap = len(answer_tokens & context_tokens)
    return overlap / len(answer_tokens)


class GroundingChecker:
    def __init__(self, min_overlap: float = 0.15, enable_nli: bool = False):
        self.min_overlap = min_overlap
        self.enable_nli = enable_nli

    def check(self, answer: str, contexts: list[str]) -> tuple[bool, float]:
        overlap = lexical_overlap(answer, contexts)
        if overlap >= self.min_overlap:
            return True, overlap
        if not self.enable_nli:
            return False, overlap
        return self._nli_check(answer, contexts, overlap)

    def _nli_check(self, answer: str, contexts: list[str], overlap: float) -> tuple[bool, float]:
        nli = _nli()
        if nli is None:
            return False, overlap
        try:
            result = nli(answer, contexts)
            return result, overlap
        except Exception:
            return False, overlap


_nli_instance: Optional[object] = None
_LABELS = ["contradiction", "neutral", "entailment"]


def _nli():
    global _nli_instance
    if _nli_instance is not None:
        return _nli_instance
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_name = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
        _nli_instance = (
            AutoTokenizer.from_pretrained(model_name),
            AutoModelForSequenceClassification.from_pretrained(model_name),
        )
    except Exception:
        _nli_instance = None
    return _nli_instance


class NliGrounding:
    def __call__(self, answer: str, contexts: list[str]) -> bool:
        pair = _nli()
        if pair is None:
            return False
        tokenizer, model = pair
        import torch

        for ctx in contexts:
            if not ctx.strip():
                continue
            inputs = tokenizer(ctx, answer, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = logits.softmax(dim=-1)[0]
            entailment = float(probs[_LABELS.index("entailment")])
            contradiction = float(probs[_LABELS.index("contradiction")])
            if entailment > contradiction and entailment > 0.4:
                return True
        return False
