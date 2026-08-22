from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.getenv("ENV_FILE", str(BASE_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    sarvam_api_key: str = ""
    groq_api_key: str = ""

    llm_provider_order: str = "groq,sarvam"
    stt_provider: Literal["sarvam", "groq", "auto"] = "auto"
    stt_language: str = "hi-IN"
    stt_model_sarvam: str = "saaras:v3"
    stt_model_groq: str = "whisper-large-v3"

    languages: str = "hi,en"
    index_dir: Path = BASE_DIR / "data" / "index"
    index_repo: str = ""
    corpus_limit: int = 50_000

    embed_model: str = "intfloat/multilingual-e5-small"
    embed_backend: Literal["torch", "onnx"] = "torch"
    embed_batch_size: int = 128

    retrieval_top_k: int = 5
    grounding_min_overlap: float = 0.15
    nli_grounding: bool = False
    offtopic_max_top1_sim: float = 0.30
    max_answer_tokens: int = 120
    llm_timeout_ms: int = 800
    chunk_strategies: str = "fixed,recursive,doc"

    # --- latency-optimized switches (Section 13 of guide) ---
    # 'extractive' = fastest, no LLM ( <50ms post-retrieval ). 'generative' = LLM polish.
    rag_mode: Literal["extractive", "generative"] = "extractive"
    use_llm: bool = False
    use_nli_verify: bool = False
    use_llm_verify: bool = False
    parallel_retrieval: bool = True
    embedding_cache_size: int = 2048
    bm25_enabled: bool = True
    dense_top_k_multiplier: int = 2  # fetch top_k * multiplier per retriever before fusion
    language_detection: Literal["fast", "langid"] = "fast"
    warmup_queries: int = 5

    @property
    def chunk_strategy_list(self) -> list[str]:
        return [s.strip() for s in self.chunk_strategies.split(",") if s.strip()]

    @property
    def language_list(self) -> list[str]:
        return [l.strip() for l in self.languages.split(",") if l.strip()]

    @property
    def provider_chain(self) -> list[str]:
        return [p.strip() for p in self.llm_provider_order.split(",") if p.strip()]


class ChunkConfig(BaseModel):
    fixed_token_size: int = 256
    fixed_overlap: int = 64
    recursive_min_tokens: int = 64
    semantic_min_tokens: int = 48
    semantic_sim_threshold: float = 0.85


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
