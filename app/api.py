from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import get_settings
from src.models.schemas import AnswerResponse, QueryRequest, VoiceRequest
from src.rag import build_agent

app = FastAPI(title="Voice-Enabled RAG", version="1.0.0")
agent = build_agent(get_settings())


class AskResponse(BaseModel):
    answer: str
    refusal: bool = False
    refusal_reason: str = ""
    grounded: bool = False
    confidence: float = 0.0
    language: str = ""
    timings_ms: dict[str, float] = Field(default_factory=dict)
    sources: list[dict] = Field(default_factory=list)


def to_api(resp: AnswerResponse) -> AskResponse:
    return AskResponse(
        answer=resp.answer,
        refusal=resp.refusal,
        refusal_reason=resp.refusal_reason,
        grounded=resp.grounded,
        confidence=resp.confidence,
        language=resp.language,
        timings_ms=resp.timings,
        sources=[{"score": s.score, "rank": s.rank, "text": s.text[:300]} for s in resp.sources],
    )


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "chunks": agent.index.total_chunks,
        "languages": agent.index.languages(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: QueryRequest) -> AskResponse:
    return to_api(agent.ask_text(req.query, req.language))


@app.post("/ask_voice", response_model=AskResponse)
def ask_voice(req: VoiceRequest) -> AskResponse:
    return to_api(agent.ask_voice(req.audio_path, req.language))
