"""Native embedder adapter for rag-local-eval-loop.
Implements required interface:
  embed(texts: list[str]) -> np.ndarray shape (N, dim)
  embed_one(text: str) -> np.ndarray shape (dim,)
  get_model() -> anything (side effect: loads model)

Wraps the real project embedder (intfloat/multilingual-e5-small) via src.embed.
"""
from __future__ import annotations

import numpy as np

from src.config import get_settings
from src.embed import build_embedder

_settings = get_settings()
# Build once; handles caching + backend selection
_inner = build_embedder(_settings)

# Force warmup
try:
    _inner.encode(["warmup"])
except Exception:
    pass


def embed(texts: list[str]) -> np.ndarray:
    """Batch embed — required by eval."""
    if not texts:
        # infer dim from a dummy call
        dummy = _inner.encode(["hi"])
        dim = dummy.shape[1] if dummy.ndim == 2 else dummy.shape[0]
        return np.zeros((0, dim), dtype=np.float32)
    return _inner.encode(texts)


def embed_one(text: str) -> np.ndarray:
    """Single embed — required by eval. Must support .reshape(1,-1) and .shape[-1]."""
    vec = _inner.encode([text])
    # _inner.encode returns (1,dim); we need (dim,)
    if vec.ndim == 2 and vec.shape[0] == 1:
        return vec[0]
    return np.asarray(vec, dtype=np.float32).reshape(-1)


def get_model():
    """Called once by eval; only side effect matters. Return model name."""
    return _inner

# Also expose legacy name expected by some checks
get_model_name = get_model
