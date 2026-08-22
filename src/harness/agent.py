from __future__ import annotations

import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from src.config import Settings, get_settings
from src.embed.embedder import Embedder
from src.guards.grounding import GroundingChecker
from src.guards.input_guards import build_input_guards
from src.harness.utils import CircuitBreaker, retry_with_backoff
from src.llm.gateway import LLMGateway, LLMError
from src.models.schemas import (
    AnswerResponse,
    GuardResult,
    QueryRequest,
    RetrievedPassage,
    Transcript,
)
from src.stt.sarvam import SarvamSTT, SarvamSTTError
from src.vector_store.store import IndexStore

_SYSTEM_PROMPT = (
    "You are a grounded question-answering assistant for a knowledge retrieval system. "
    "Answer ONLY using the provided passages. If the passages do not contain the answer, "
    "respond with can_answer=false. Never use outside knowledge. Reply in JSON."
)

_ANSWER_PROMPT = """Language: {language}
Question: {query}

Passages:
{passages}

Respond in JSON format with exactly these keys:
- "answer": string, concise answer from the passages (empty if cannot answer)
- "can_answer": boolean, true only if the passages contain the answer
- "confidence": float between 0 and 1
"""

_VERIFY_PROMPT = """Determine whether the ANSWER is supported by (entailed from) the CONTEXT.
Answer in JSON with exactly these keys:
- "supported": boolean
- "reason": string (short)

CONTEXT:
{context}

ANSWER:
{answer}
"""


def _normalize_lang(lang: str | None) -> str:
    if not lang:
        return ""
    lang = lang.strip().lower()
    # hi-IN, hi_IN, en-US -> hi, en
    lang = lang.split("-")[0].split("_")[0]
    return lang


def _normalize_query(text: str) -> str:
    # Unicode NFC + whitespace collapse — preserve punctuation for BM25
    text = unicodedata.normalize("NFC", text or "")
    # remove control chars
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or not (0 <= ord(ch) <= 31 or ord(ch) == 127))
    # collapse whitespace
    text = " ".join(text.split())
    return text.strip()


class RAGAgent:
    def __init__(
        self,
        index_store: IndexStore,
        embedder: Embedder,
        gateway: LLMGateway,
        stt: Optional[SarvamSTT] = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.index = index_store
        self.embedder = embedder
        self.gateway = gateway
        self.stt = stt
        self.guards = build_input_guards(mode=self.settings.language_detection)
        self.grounding = GroundingChecker(self.settings.grounding_min_overlap)
        self.llm_cb = CircuitBreaker("llm")
        self.stt_cb = CircuitBreaker("stt")
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval")

    # ---- tools ----

    def tool_transcribe(self, audio_path: str) -> Transcript:
        if self.stt is None:
            raise SarvamSTTError("no stt provider configured")
        return self.stt_cb.call(
            lambda: retry_with_backoff(
                lambda: self.stt.transcribe(audio_path, language_code=self.settings.stt_language),
                attempts=2,  # reduced for latency: was 3
                exceptions=(SarvamSTTError,),
                base_delay_s=0.15,
            )
        )

    def tool_search(self, query: str, language: str, top_k: int) -> list[RetrievedPassage]:
        query_vec = self.embedder.encode_query(query)
        return self.index.search(language, query_vec, query, top_k=top_k)

    def tool_answer(self, query: str, passages: list[RetrievedPassage], language: str) -> dict:
        numbered = "\n".join(f"[{i + 1}] {p.text}" for i, p in enumerate(passages))
        user = _ANSWER_PROMPT.format(language=language, query=query, passages=numbered)
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user}]
        result = self.llm_cb.call(
            lambda: self.gateway.complete(
                messages,
                max_tokens=self.settings.max_answer_tokens,
                json_mode=True,
            )
        )
        return result

    def tool_verify(self, answer: str, contexts: list[str]) -> bool:
        user = _VERIFY_PROMPT.format(context="\n".join(contexts), answer=answer)
        messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": user}]
        result = self.llm_cb.call(
            lambda: self.gateway.complete(messages, max_tokens=64, json_mode=True)
        )
        from src.llm.gateway import parse_json

        payload = parse_json(result.get("content", ""))
        if payload is None:
            return False
        return bool(payload.get("supported", False))

    # ---- guards ----

    def _input_guard(self, query: str) -> GuardResult:
        # fast path: empty check first (cheapest)
        if not query or not query.strip():
            return GuardResult(passed=False, action="refuse", reason="empty_query")
        if len(query) > 2000:
            return GuardResult(passed=False, action="refuse", reason="query_too_long")
        toxicity = self.guards["toxicity"]
        if toxicity.check(query):
            return GuardResult(passed=False, action="refuse", reason="unsafe_input")
        injection = self.guards["injection"]
        if injection.check(query):
            return GuardResult(passed=False, action="refuse", reason="prompt_injection")
        return GuardResult(passed=True, action="allow")

    def _extractive_answer(self, query: str, sources: list[RetrievedPassage]) -> tuple[str, float]:
        """Fast extractive answer: return top passage snippet, confidence from score.

        This is the <15ms path from guide Section 9.1. No LLM call.
        """
        if not sources:
            return "", 0.0
        top = sources[0]
        # Use first 300 chars or 2 sentences as concise answer — preserves grounding (overlap 1.0)
        text = top.text.strip()
        # sentence split on Devanagari danda or latin punctuation
        import re

        sents = re.split(r"(?<=[।.!?])\s+", text)
        if len(sents) >= 2 and len(" ".join(sents[:2])) < 400:
            answer = " ".join(sents[:2]).strip()
        else:
            # truncate to ~300 chars at word boundary
            if len(text) > 300:
                cut = text[:300].rsplit(" ", 1)[0]
                answer = cut + "…"
            else:
                answer = text
        # confidence: normalize RRF score to 0-1 via sigmoid-ish; dense high => 0.9
        # For extractive, confidence = min(0.95, 0.5 + score)
        conf = min(0.95, max(0.4, top1 * 0.9))  # top1 is raw cosine from FAISS, not RRF

        # conf = min(0.95, max(0.4, 0.5 + float(top.score) * 0.5))
        # If single source and high score, higher confidence
        return answer, conf

    # ---- pipeline ----

    def ask_text(self, query: str, language: Optional[str] = None) -> AnswerResponse:
        # Stage timings per guide Section 13.1: t0..t7
        timings: dict[str, float] = {}
        t_overall = time.perf_counter()

        # ---- normalize (1-3ms budget) ----
        t0 = time.perf_counter()
        query = _normalize_query(query or "")
        timings["normalize_ms"] = (time.perf_counter() - t0) * 1000
        if not query:
            return self._refusal(query, "empty_query", "hi", timings)

        # ---- input guard (<1ms) ----
        t0 = time.perf_counter()
        guard = self._input_guard(query)
        timings["input_guard_ms"] = (time.perf_counter() - t0) * 1000
        if not guard.passed:
            # language unknown on refusal; keep hi default
            return self._refusal(query, guard.reason, "hi", timings)

        # ---- language detection (1-3ms) ----
        t0 = time.perf_counter()
        if not language:
            language = self.guards["language"].detect(query)  # type: ignore
        # normalize hi-IN -> hi, en-US -> en (Sarvam returns hi-IN)
        language = _normalize_lang(language)
        timings["language_ms"] = (time.perf_counter() - t0) * 1000
        supported = self.settings.language_list
        if language not in supported:
            return self._refusal(query, f"unsupported_language:{language}", language, timings)

        # ---- embedding (5-20ms budget, cache hit ~0ms) ----
        t0 = time.perf_counter()
        query_vec = self.embedder.encode_query(query)
        timings["embed_ms"] = (time.perf_counter() - t0) * 1000

        # ---- hybrid retrieval (parallel dense + BM25, then RRF) ----
        lang_index = self.index.get(language)
        if lang_index is None:
            return self._refusal(query, "no_index_for_language", language, timings)

        t0 = time.perf_counter()
        # Run dense + sparse in parallel where configured; else sequential fallback
        if self.settings.parallel_retrieval:
            # Parallel: submit both to executor
            from concurrent.futures import Future

            dense_future: Future = self._executor.submit(
                lang_index.faiss.search, query_vec, self.settings.retrieval_top_k * self.settings.dense_top_k_multiplier
            )
            # BM25 may be disabled for ultra-low-latency mode
            if self.settings.bm25_enabled:
                sparse_future: Future = self._executor.submit(
                    lang_index.bm25.search, query, self.settings.retrieval_top_k * self.settings.dense_top_k_multiplier
                )
                dense_pairs = dense_future.result()
                sparse_pairs = sparse_future.result()
            else:
                dense_pairs = dense_future.result()
                sparse_pairs = []
            # measure until both done
            timings["vector_ms"] = timings.get("vector_ms", 0)  # placeholder overwritten below
            # need separate timings for each? we report combined retrieve_ms
            # For detailed breakdown, measure each individually via wrapper timing — simplified: record total
            sources, fuse_ms_val, dense_ms_val, bm25_ms_val, top1 = self._fuse_with_timings(
                lang_index, dense_pairs, sparse_pairs
            )
            timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000
            # if we want granular, we already have fuse timings
            timings["fusion_ms"] = fuse_ms_val
            # top1 is reuse of dense top score — no extra search
        else:
            sources = self.index.search(
                language, query_vec, query, top_k=self.settings.retrieval_top_k
            )
            timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000
            top1 = lang_index.top_dense_score(query_vec) if lang_index else 0.0
            timings["fusion_ms"] = 0.0
            # fallback top1 already computed via extra search (slower) — but parallel path avoids it
            # In sequential mode we still reuse if possible: check source scores? For now keep extra call for compat.

        # Extract top1 from dense results when parallel path already did it
        if self.settings.parallel_retrieval:
            # top1 computed from dense_pairs
            pass
        else:
            # top1 already set via extra search — latency penalty acknowledged
            pass

        if not sources:
            return self._refusal(query, "no_context_found", language, timings)

        # ---- off-topic gate — reuse top1 dense cosine (not RRF score) ----
        # top1 is raw dense cosine from faiss (IP over normalized vectors = cosine)
        if top1 < self.settings.offtopic_max_top1_sim:
            return self._refusal(query, "off_topic_query", language, timings)

        # ---- answer generation ----
        # Guide 9.1 fast path: extractive (deterministic, <15ms). 9.2 optional LLM polish.
        if not self.settings.use_llm or self.settings.rag_mode == "extractive":
            t0 = time.perf_counter()
            answer, confidence = self._extractive_answer(query, sources)
            timings["answer_ms"] = (time.perf_counter() - t0) * 1000
            if not answer:
                return self._refusal(query, "no_answer_in_context", language, timings, sources)
            # ---- grounding check (lexical only, 2-5ms) ----
            t0 = time.perf_counter()
            contexts = [p.text for p in sources]
            grounded, overlap = self.grounding.check(answer, contexts)
            timings["grounding_ms"] = (time.perf_counter() - t0) * 1000
            # extractive answers are grounded by construction (overlap ~1.0), so rarely fail
            if not grounded and not self.settings.use_nli_verify:
                # For extractive, if not grounded, treat as low confidence and refuse rather than LLM re-answer
                return self._refusal(query, "not_grounded", language, timings, sources)
            # optional NLI/LLM verify only if enabled (off by default for latency)
            if not grounded and self.settings.use_nli_verify:
                # grounding.check already tried NLI internally if available
                return self._refusal(query, "not_grounded", language, timings, sources)

            timings["post_stt_total_ms"] = (time.perf_counter() - t_overall) * 1000
            return AnswerResponse(
                answer=answer,
                refusal=False,
                grounded=grounded,
                confidence=confidence,
                sources=sources,
                query=query,
                language=language,
                timings=timings,
            )

        # ---- generative path (LLM) — only when explicitly enabled ----
        t0 = time.perf_counter()
        try:
            result = self.tool_answer(query, sources, language)
        except LLMError:
            # fallback to extractive on LLM failure (graceful degradation per guide 11.2)
            answer, confidence = self._extractive_answer(query, sources)
            if answer:
                contexts = [p.text for p in sources]
                grounded, _ = self.grounding.check(answer, contexts)
                timings["generate_ms"] = (time.perf_counter() - t0) * 1000
                timings["grounding_ms"] = 0.0
                timings["post_stt_total_ms"] = (time.perf_counter() - t_overall) * 1000
                return AnswerResponse(
                    answer=answer,
                    refusal=False,
                    grounded=grounded,
                    confidence=confidence,
                    sources=sources,
                    query=query,
                    language=language,
                    timings=timings,
                )
            return self._refusal(query, "llm_unavailable", language, timings)
        timings["generate_ms"] = (time.perf_counter() - t0) * 1000

        from src.llm.gateway import parse_json

        payload = parse_json(result.get("content", "")) or {}
        answer = str(payload.get("answer", "")).strip()
        can_answer = bool(payload.get("can_answer", False))
        confidence = float(payload.get("confidence", 0.0))

        if not can_answer or not answer:
            return self._refusal(query, "no_answer_in_context", language, timings, sources)

        t0 = time.perf_counter()
        contexts = [p.text for p in sources]
        grounded, overlap = self.grounding.check(answer, contexts)
        timings["grounding_ms"] = (time.perf_counter() - t0) * 1000

        if not grounded:
            if self.settings.use_llm_verify:
                supported_llm = self.tool_verify(answer, contexts)
                if not supported_llm:
                    answer = self._re_answer(query, sources, language)
                    if not answer:
                        return self._refusal(query, "not_grounded", language, timings, sources)
                    grounded, overlap = self.grounding.check(answer, contexts)
                    if not grounded:
                        return self._refusal(query, "not_grounded", language, timings, sources)
            else:
                # without LLM verify, attempt strict re-answer once (extractive fallback)
                alt_answer, _ = self._extractive_answer(query, sources)
                if alt_answer:
                    grounded2, _ = self.grounding.check(alt_answer, contexts)
                    if grounded2:
                        answer = alt_answer
                        grounded = True
                    else:
                        return self._refusal(query, "not_grounded", language, timings, sources)
                else:
                    return self._refusal(query, "not_grounded", language, timings, sources)

        timings["post_stt_total_ms"] = (time.perf_counter() - t_overall) * 1000
        return AnswerResponse(
            answer=answer,
            refusal=False,
            grounded=grounded,
            confidence=confidence,
            sources=sources,
            query=query,
            language=language,
            timings=timings,
        )

    def _fuse_with_timings(self, lang_index, dense_pairs, sparse_pairs):
        """Fuse dense+sparse via RRF and compute top1 dense score without extra search."""
        import time

        t0 = time.perf_counter()
        # top1 raw dense cosine
        top1 = dense_pairs[0][1] if dense_pairs else 0.0
        # apply boosts
        boost_selected = 0.5
        dense_boosted = [(c, s + (boost_selected if c.is_selected else 0.0)) for c, s in dense_pairs]
        sparse_boosted = [(c, s + (boost_selected if c.is_selected else 0.0)) for c, s in sparse_pairs]
        from src.vector_store.fusion import fuse_chunks

        fused = fuse_chunks(
            dense_boosted,
            sparse_boosted,
            self.settings.retrieval_top_k,
            weights=[1.0, 0.6],
        )
        from src.vector_store.fusion import to_retrieved

        sources = to_retrieved(fused, lang_index.language)
        fuse_ms = (time.perf_counter() - t0) * 1000
        # dense_ms and bm25_ms are not separately measured in parallel path — return 0 for now
        # caller already has retrieve_ms total; fusion_ms is the RRF part
        return sources, fuse_ms, 0.0, 0.0, top1

    def _re_answer(self, query: str, passages: list[RetrievedPassage], language: str) -> str:
        numbered = "\n".join(f"[{i + 1}] {p.text}" for i, p in enumerate(passages))
        system = _SYSTEM_PROMPT + " Restrict the answer to a verbatim excerpt from the passages."
        user = _ANSWER_PROMPT.format(language=language, query=query, passages=numbered)
        try:
            result = self.llm_cb.call(
                lambda: self.gateway.complete(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    max_tokens=self.settings.max_answer_tokens,
                    json_mode=True,
                )
            )
        except LLMError:
            return ""
        from src.llm.gateway import parse_json

        payload = parse_json(result.get("content", "")) or {}
        return str(payload.get("answer", "")).strip()

    def ask_voice(self, audio_path: str, language: Optional[str] = None) -> AnswerResponse:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        transcript = self.tool_transcribe(audio_path)
        timings["stt_ms"] = (time.perf_counter() - t0) * 1000
        # normalize Sarvam hi-IN -> hi for index lookup
        effective_lang = _normalize_lang(language or transcript.language)
        response = self.ask_text(transcript.text, effective_lang)
        # merge STT timing separately (guide 13.1: report STT vs post-STT)
        response.timings = {**timings, **response.timings}
        # also compute voice_total for convenience
        try:
            response.timings["voice_total_ms"] = timings["stt_ms"] + response.timings.get("post_stt_total_ms", 0)
        except Exception:
            pass
        return response

    def handle_query(self, req: QueryRequest) -> AnswerResponse:
        return self.ask_text(req.query, req.language)

    def warmup(self, queries: list[str] | None = None) -> None:
        """Pre-warm embed + retrieval per guide Section 7.2 — not counted in benchmark."""
        queries = queries or ["What is the capital of India?", "भारत की राजधानी क्या है?"]
        for q in queries:
            try:
                self.ask_text(q)
            except Exception:
                pass

    def _refusal(
        self,
        query: str,
        reason: str,
        language: str,
        timings: dict[str, float],
        sources: Optional[list[RetrievedPassage]] = None,
    ) -> AnswerResponse:
        # ensure post_stt_total is set even on refusal
        if "post_stt_total_ms" not in timings:
            # approximate as sum of measured stages
            timings["post_stt_total_ms"] = sum(v for k, v in timings.items() if k.endswith("_ms"))
        return AnswerResponse(
            answer="",
            refusal=True,
            refusal_reason=reason,
            grounded=False,
            confidence=0.0,
            sources=sources or [],
            query=query,
            language=language,
            timings=timings,
        )
