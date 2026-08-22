from __future__ import annotations

from src.config import Settings, get_settings
from src.llm.gateway import LLMGateway, LLMProvider

GROQ_BASE = "https://api.groq.com/openai/v1"
SARVAM_BASE = "https://api.sarvam.ai/v1"

GROQ_MODELS = ["meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.1-8b-instant"]
SARVAM_MODELS = ["sarvam-30b", "sarvam-105b"]


def build_gateway(settings: Settings | None = None) -> LLMGateway:
    settings = settings or get_settings()
    registry = {
        "groq": LLMProvider("groq", GROQ_BASE, settings.groq_api_key, GROQ_MODELS[0]),
        "sarvam": LLMProvider("sarvam", SARVAM_BASE, settings.sarvam_api_key, SARVAM_MODELS[0]),
    }
    providers = [registry[name] for name in settings.provider_chain if name in registry]
    return LLMGateway(providers, timeout_ms=settings.llm_timeout_ms)
