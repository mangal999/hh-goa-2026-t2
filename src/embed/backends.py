from __future__ import annotations

import numpy as np

from src.embed.embedder import Embedder


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device or "cpu")
        self.model.eval()
        # warm the model (allocate buffers) - avoids first-query latency spike
        try:
            self.model.encode(["warmup"], normalize_embeddings=True, convert_to_numpy=True)
        except Exception:
            pass

    def encode(self, texts: list[str]) -> np.ndarray:
        # e5 expects "query: " prefix for queries; caller should add if needed
        # Use batch-optimized encode with no progress bar
        vecs = self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)


class OnnxEmbedder(Embedder):
    def __init__(self, model_path: str, tokenizer_path: str | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
        self._input_names = [i.name for i in self.session.get_inputs()]

    def encode(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="np")
        feeds = {name: encoded[name] for name in self._input_names if name in encoded}
        vecs = self.session.run(None, feeds)[0]
        norm = np.linalg.norm(vecs, axis=1, keepdims=True)
        return (vecs / np.maximum(norm, 1e-9)).astype(np.float32)
