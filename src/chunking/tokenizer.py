from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[^\s]+")

_SENT_BOUND = re.compile(r"(?<=[।.!?])\s+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def word_count(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def split_sentences(text: str) -> list[str]:
    parts = _SENT_BOUND.split(text.strip())
    return [p.strip() for p in parts if p.strip()]
