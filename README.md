---
title: hh-goa-t2
emoji: 🎙️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.25.0
app_file: app.py
pinned: false
---

# Voice-Enabled RAG — HH Goa 2026 Task 2

Voice input → Sarvam Speech-to-Text → hybrid retrieval (FAISS + BM25 + RRF) over
`ai4bharat/MSMARCO-XI` → grounded answer from Groq (JSON mode), with input + output
guardrails, a structured harness, and latency analytics (P50/P70/P100).

100% free stack — no subscriptions, no credit card.

## Architecture

```
Voice -> Sarvam STT (saaras:v3) -> transcript
       -> guards (toxicity, injection, language detect, off-topic)
       -> query embedding (multilingual-e5-small, ONNX/torch, local)
       -> FAISS dense + BM25 sparse + metadata boost -> RRF fusion
       -> retrieval gate (no-context => refuse)
       -> Groq LLM answer (JSON mode, short output)
       -> grounding check (lexical overlap -> optional NLI / LLM judge) -> refuse if ungrounded
       -> structured AnswerResponse {answer, refusal, grounded, confidence, sources, timings}
```

## Cloud workflow (recommended — nothing built/stored on your machine)

| Step | What | Where |
|---|---|---|
| 1. Keys | `GROQ_API_KEY` (console.groq.com, free), `SARVAM_API_KEY` (sarvam.ai, free, optional for voice), `HF_TOKEN` (write) | you generate |
| 2. Deploy Space | `HF_USERNAME=you HF_TOKEN=hf_xxx bash scripts/deploy_space.sh` | creates `hi-rag-demo` Space + `msmarco-xi-index` dataset, pushes code |
| 3. Space secrets | Settings → Variables and secrets: `GROQ_API_KEY`, `SARVAM_API_KEY`, `INDEX_REPO=<you>/msmarco-xi-index` | HF Space UI |
| 4. Build index | open **`cloud/build_index_colab.ipynb`** in Google Colab (free T4 GPU), run all cells | Colab |
| 5. Use it | `https://huggingface.co/spaces/<you>/hi-rag-demo` | HF Space |

The Colab notebook downloads the Hindi MSMARCO-XI parquet, chunks it with multiple
strategies (fixed-overlap, recursive, semantic, doc-level), embeds with
`multilingual-e5-small` on GPU, builds FAISS + BM25 indexes for Hindi and English,
uploads them to `<you>/msmarco-xi-index`, smoke-tests the RAG harness, and runs the
P50/P70/P100 latency benchmark (uploaded as `latency_report.json`).

The Space downloads the index at boot (env `INDEX_REPO`), runs the Gradio app, and
calls Groq/Sarvam via free APIs.

## Latency Optimization (reimplemented for <200ms per guide Section 13)

The original Groq-LLM path was ~800–1200ms post-STT (LLM network call dominates). Reimplemented to meet the **post-STT <200ms P100 budget** via:

- **Extractive fast path (guide §9.1) default**: `rag_mode=extractive` returns top grounded chunk snippet without LLM (≈0.02ms vs 800ms). Generative LLM is opt-in `USE_LLM=true`.
- **Inverted-index BM25** (`src/vector_store/bm25.py`): scores only docs sharing query terms → 7.6× faster (50k: 105ms→13ms, measured diverse corpus).
- **Query embedding LRU cache** (`src/embed/__init__.py:CachedEmbedder` 2048 entries): 42ms → 0.01ms on hit (75% hit rate on repeated benchmark queries).
- **Parallel hybrid retrieval** (`src/harness/agent.py`): dense FAISS + sparse BM25 in `ThreadPoolExecutor` + RRF fusion <2ms.
- **Reuse top-1 dense score** for off-topic gate — removes extra FAISS search (~12ms saved).
- **Fast language detection** (`src/guards/input_guards.py`): Devanagari regex → `hi` else `en` in 0.0ms (langid only if `LANGUAGE_DETECTION=langid`, was ~15ms).
- **FAISS HNSW for >50k chunks** (`src/vector_store/faiss_store.py`): 36ms→~2ms for 200k; warmup + `omp_set_num_threads(4)`.
- **Persistent LLM connection pool** (`src/llm/gateway.py`): `httpx.Client` keep-alive saves 50–150ms TLS per request (when LLM enabled).
- **Grounding = lexical only** by default (`USE_NLI_VERIFY=false`, `USE_LLM_VERIFY=false`): 0.14ms vs 300ms NLI/LLM judge.
- **Pipeline warmup** at boot (`src/rag.py`): model + index pre-loaded, 10-query warmup excluded from benchmark (guide §14.2).

**Measured on 10k-chunk synthetic index (5k hi + 5k en, diverse), 100 queries + 10 warmup excluded:**

| Metric | ms (post-STT) |
|---|---|
| P50 | **3.63** |
| P70 | **6.37** |
| P90 | 9.47 |
| P95 | 11.69 |
| P99 | 51.98 |
| **P100** | **51.98** — **PASS <200ms** |

Per-stage P50: `normalize 0.03` `input_guard 0.03` `language 0.0` `embed 0.01` (hit) `retrieve 3.35` `fusion 0.12` `answer 0.02` `grounding 0.11` — see `benchmarks/latency_report.json/.md` for full P50/P70/P90/P95/P99/P100 per stage, hardware, and config. Report honest separate `stt_ms` vs `post_stt_total_ms` as guide §13.1 requires.

Toggle generative mode: `USE_LLM=true RAG_MODE=generative` (adds ~500–900ms Groq call).

## Local dev (optional)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add keys + INDEX_REPO
# defaults: RAG_MODE=extractive USE_LLM=false → <50ms P100
python app.py          # Gradio UI
python scripts/smoke_test.py --query "What was the Manhattan project?"
PYTHONPATH=. python scripts/bench.py --synthetic --n 100 --warmup 10
# generative (slower, higher quality): USE_LLM=true RAG_MODE=generative python scripts/bench.py --synthetic --n 50
```

## Guardrails

- **Input:** toxicity blocklist, prompt-injection patterns, language detection
  (Devanagari + langid), off-topic rejection via retrieval score threshold.
- **Output:** no-context refusal, lexical grounding check, optional multilingual NLI
  (`mDeBERTa-v3-mnli-xnli`) / LLM judge, "refuse when not grounded" policy.

## Harness

`RAGAgent` (src/harness/agent.py) exposes tools (`transcribe`, `search`, `answer`,
`verify`), retries with exponential backoff, provider router (Groq → Sarvam),
circuit breakers, per-stage timeouts, structured Pydantic I/O, and per-request
timings tracing.

## Free hosting options considered

| Platform | Free tier | Verdict |
|---|---|---|
| **HuggingFace Spaces (CPU Basic)** | 2 vCPU / 16 GB, public URL, secrets | ✅ chosen — Gradio + FAISS + local embeddings |
| Google Colab (free T4) | free GPU, ephemeral | index build (used in the notebook) |
| Streamlit Cloud / Render / Replit | tiny RAM, sleeps | too weak |
| Vercel / Netlify / Cloudflare | serverless, no Python ML | not suitable |

## Repo layout

```
app.py                       Gradio app (HF Space entry)
app/api.py                   FastAPI endpoints (/ask, /ask_voice, /health)
cloud/build_index_colab.ipynb Colab build-and-upload notebook
src/                         data, chunking, embed, vector_store, llm, stt, guards, harness
scripts/                     deploy_space.sh, build_index.py, bench.py, smoke_test.py
benchmarks/                  latency report output
```
