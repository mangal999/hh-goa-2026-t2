from __future__ import annotations

from src.config import Settings, get_settings
from src.embed.embedder import Embedder
from src.embed import build_embedder
from src.harness.agent import RAGAgent
from src.llm.factory import build_gateway
from src.stt.groq import GroqSTT
from src.stt.sarvam import SarvamSTT
from src.vector_store.store import IndexStore


def build_agent(
    settings: Settings | None = None,
    index_store: IndexStore | None = None,
    embedder: Embedder | None = None,
) -> RAGAgent:
    settings = settings or get_settings()
    store = index_store or IndexStore()
    if store.total_chunks == 0:
        if settings.index_repo:
            from src.vector_store.download import download_index

            download_index(settings.index_repo, settings.index_dir)
        if settings.index_dir.exists():
            store.load(settings.index_dir)
    emb = embedder or build_embedder(settings)
    # Warm embedder on dummy query so first real query doesn't pay model init cost
    try:
        emb.encode(["warmup"])
    except Exception:
        pass
    gateway = build_gateway(settings)
    stt = None
    # auto mode: prefer Sarvam if key present, else Groq Whisper if groq key present
    provider = settings.stt_provider
    if provider == "auto":
        if settings.sarvam_api_key and settings.sarvam_api_key != "sk_xxx":
            stt = SarvamSTT(settings.sarvam_api_key, model=settings.stt_model_sarvam)
        elif settings.groq_api_key and settings.groq_api_key != "gsk_xxx":
            stt = GroqSTT(settings.groq_api_key, model=settings.stt_model_groq)
    elif provider == "sarvam" and settings.sarvam_api_key:
        stt = SarvamSTT(settings.sarvam_api_key, model=settings.stt_model_sarvam)
    elif provider == "groq" and settings.groq_api_key:
        stt = GroqSTT(settings.groq_api_key, model=settings.stt_model_groq)
    agent = RAGAgent(store, emb, gateway, stt, settings)
    # Warm harness caches if index exists — not counted in benchmark per guide 14.2
    if store.total_chunks > 0:
        try:
            agent.warmup()
        except Exception:
            pass
    return agent
