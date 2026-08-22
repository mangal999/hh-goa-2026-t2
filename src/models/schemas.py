from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Transcript(BaseModel):
    text: str
    language: str = "hi"
    confidence: float = 1.0
    source: str = "sarvam"


class PassageRecord(BaseModel):
    passage_id: str
    text: str = ""
    eng_text: str = ""
    is_selected: int = 0
    url: Optional[str] = None
    title: Optional[str] = None
    language: str = "hi"


class DocumentRecord(BaseModel):
    query_id: str
    query: str
    eng_query: str = ""
    answer: str = ""
    eng_answer: str = ""
    query_type: str = "UNKNOWN"
    target_lang: str = "hi"
    source_lang: str = "eng_Latn"
    passages: list[PassageRecord] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    passage_id: str
    query_id: Optional[str] = None
    text: str
    language: str
    query_type: str = "UNKNOWN"
    is_selected: int = 0
    url: Optional[str] = None
    title: Optional[str] = None
    strategy: str = "fixed"
    doc_level: bool = False


class RetrievedPassage(BaseModel):
    chunk_id: str
    passage_id: str
    text: str
    score: float
    rank: int = 0
    language: str = "hi"


class GuardResult(BaseModel):
    passed: bool = True
    action: Literal["allow", "refuse", "redirect"] = "allow"
    reason: str = ""


class AnswerResponse(BaseModel):
    answer: str
    refusal: bool = False
    refusal_reason: str = ""
    grounded: bool = False
    confidence: float = 0.0
    sources: list[RetrievedPassage] = Field(default_factory=list)
    query: str = ""
    language: str = "hi"
    timings: dict[str, float] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str
    language: Optional[str] = None
    top_k: int = 5


class VoiceRequest(BaseModel):
    audio_path: str
    language: Optional[str] = None
