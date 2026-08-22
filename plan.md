# Plan: Voice-Enabled RAG on MSMARCO-XI (HH Goa 2026 - Task 2)

Status: **implemented** (v1). Build is 100% cloud-first (Google Colab + HuggingFace Hub); nothing is built or stored on the local machine.

---

## 1. Pipeline Overview

```
[Voice/Mic] -> Sarvam STT (saaras:v3) -> transcript
             -> Guardrail #1: input guard - toxicity blocklist, prompt-injection patterns,
                language detection (Devanagari + langid), route to hi/en index or refuse
             -> Query embedding (intfloat/multilingual-e5-small, torch/ONNX, runs locally on
                the Space CPU; torch only + model in RAM)
             -> Hybrid retrieval: FAISS dense + BM25 sparse + is_selected boost -> RRF fusion
             -> Guardrail #2: retrieval gate - no context => refuse; top-1 dense cosine below
                threshold => off-topic refuse
             -> Groq LLM answer generation (JSON mode, short output, temperature 0)
             -> Guardrail #3: grounding - lexical overlap -> optional multilingual NLI
                (mDeBERTa-v3-mnli-xnli) / LLM judge -> "refuse when not grounded"
             -> Structured AnswerResponse {answer, refusal, grounded, confidence, sources, timings}
```

## 2. Key Decisions

| Decision | Choice | Why |
|---|---|---|
| STT | **Sarvam** `saaras:v3` (REST `/speech-to-text`, `hi-IN`) | Task allows Sarvam or ElevenLabs. Sarvam has free starter credits (no card), ₹30/hr of audio, native 22 Indic langs, matches the Indic dataset. Key-gated in code: voice tab enables automatically when `SARVAM_API_KEY` secret is present. |
| LLM (answer gen) | **Groq** (Llama-4-Scout-17B / Llama-3.1-8B fallback), OpenAI-compatible, JSON mode | Free, no card, LPU sub-200ms time-to-first-token - required to hit the latency target. |
| LLM fallback | **Sarvam** LLM (`sarvam-30b`) via provider router | Free credits; automatic failover if Groq is down/rate-limited. |
| Embeddings | `intfloat/multilingual-e5-small` (384-d), torch backend default (ONNX backend optional) | Fast (~5-40ms/query CPU), good Indic script coverage, no API latency, free. Model cached on the Space at boot. |
| Vector DB | **FAISS** in-memory (`IndexFlatIP`) + **BM25** (`rank_bm25`) + RRF fusion; per-language indexes | Sub-ms-30ms search at ~300-500K vectors on free CPU; zero cost. |
| Language scope | Hindi (`hi`) + English (`en`) corpora, built from `hintrain.parquet` | One parquet file (778K rows) supplies both: `Translated_passages` -> hi, `English_passages` -> en. Highest-value demo, keeps index small. |
| Hosting | **HuggingFace Spaces (free CPU Basic)** + **Google Colab (free T4)** for the build | Free forever, 2 vCPU/16GB, public Gradio app, secrets, no card. |
| Index storage | Public HF **dataset repo** `<user>/msmarco-xi-index` | Space downloads it at boot (env `INDEX_REPO`). |

## 3. Dataset (ai4bharat/MSMARCO-XI)

- 14 Indic languages translated from MS MARCO. One Hub **config `default`** (11.5M rows); per-language parquet files under `train/` and `validation/`.
- Schema (confirmed from `ms_marco_translations.py` / `info` API):
  `source_lang`, `target_lang`, `meta`, `query` (translated), `Answer` (translated), `query_id`, `query_type`, `passages {is_selected[], English_passages[], Translated_passages[]}`, `Eng_Query`, `Eng_Answer`.
- We use `train/hintrain.parquet` (778,638 rows, single row group ~9.7GB decoded) for the corpus and `validation/hinval.parquet` for benchmark queries.
- **Language filter:** `load_dataset(..., "hi")` fails on the Hub (only `default` config exposed), so the loader streams/downloads the per-language parquet and filters rows by `target_lang` prefix (`hin_*`). Rows are read via `pyarrow` with an Arrow-table slice **before** decoding (RAM-safe on Colab).

## 4. Chunking Strategy (requirement #2 - "vast")

Each passage is chunked with **multiple strategies**, all stored and indexed together (metadata-aware):

1. **Metadata-aware** - every chunk carries `passage_id`, `query_type`, `language`, `is_selected`, `url`, `title`, `strategy`, `doc_level`. Enables filtering and `is_selected` score boost.
2. **Fixed-size with overlap** - 256 tokens, 64-token overlap (tokenizer handles Devanagari word boundaries via whitespace regex).
3. **Recursive structure-aware** - sentence-boundary splitting (Devanagari `।` + `. ! ?`) with overlap carry-over, falls back to fixed windows; keeps sentence integrity.
4. **Semantic splitting** - sentence-group merging by running cosine similarity of chunk embeddings (configurable threshold).
5. **Dual granularity** - passage-level chunks (precision) + full-document chunks (`doc_level`, recall).

Hybrid retrieval:
- **Dense:** FAISS IP search over normalized e5-small embeddings.
- **Sparse:** BM25 - strong for exact-name/entity queries.
- **Metadata boost:** `is_selected=1` passages get a score bump.
- **Fusion:** Reciprocal Rank Fusion (RRF, k=60) over dense+sparse, weighted (dense 1.0 / sparse 0.6).
- **Off-topic gate** uses raw top-1 dense cosine (not the RRF score) vs a threshold.

## 5. Offline Indexing Pipeline (runs in Google Colab, free T4 GPU)

Cloud notebook: `cloud/build_index_colab.ipynb`

1. Install deps; read Colab secrets (`HF_TOKEN`, `GROQ_API_KEY`).
2. Clone the project source from the HF Space `<user>/hi-rag-demo` (single source of truth).
3. `hf_hub_download` `train/hintrain.parquet` + `validation/hinval.parquet` to `/content`.
4. `load_documents_from_parquet` -> normalized `DocumentRecord` list (default 50K rows).
5. For each target language (`hi`, `en`): build corpus (selected passages first, capped), dedupe by text hash, chunk with configured strategies, embed on GPU (batch 256), build FAISS index, save `data/index/<lang>/index.faiss` + `index.jsonl` (chunk metadata).
6. Upload `data/index/` + `manifest.json` to the HF **dataset repo** `<user>/msmarco-xi-index`.
7. Smoke-test the RAG harness; run the P50/P70/P100 benchmark (Cell 9) and upload `latency_report.json`.

Expected index: ~300-500K chunks per language, ~0.5-1GB - fits the free Space's 16GB RAM.

## 6. Runtime Stack (HuggingFace Space)

- `app.py` (Gradio, root of Space repo) - voice + text tabs.
- At boot `build_agent` loads the index: if `INDEX_REPO` env is set and `data/index` is empty, it `snapshot_download`s the dataset repo.
- Secrets (Space Settings -> Variables and secrets): `GROQ_API_KEY`, `SARVAM_API_KEY` (optional), `INDEX_REPO`.
- `app/api.py` - FastAPI `GET /health`, `POST /ask`, `POST /ask_voice`.

## 7. Harness / Orchestration (requirement #5)

`src/harness/agent.py` - a structured `RAGAgent`, not a raw prompt-in/text-out call:

- **Tools:** `transcribe(audio)`, `search(query, filters)`, `answer(query, context)`, `verify(claim, context)`, plus `_re_answer` refine path.
- **Retries:** exponential backoff + jitter on STT/LLM 429/5xx; `retry-after` honored.
- **Structured I/O:** Pydantic schemas for every stage (`Transcript`, `RetrievedPassage`, `AnswerResponse`, `GuardResult`, `QueryRequest`, `VoiceRequest`); LLM forced to JSON mode and parsed/validated; retry on parse failure.
- **Error recovery:** provider router (Groq -> Sarvam) via `LLMGateway`; circuit breakers (`CircuitBreaker`) around LLM and STT; graceful `_refusal` fallbacks ("llm_unavailable", "no_context_found").
- **Observability:** every stage timed (`time.perf_counter`), collected into `response.timings` (ms), plus per-request traces in the bench.

## 8. Guardrails (requirement #6 - "know when not to answer")

Input-side (`src/guards/input_guards.py`):
- **ToxicityGuard** - curated hi/en blocklist; refuse `unsafe_input`.
- **InjectionGuard** - prompt-injection/jailbreak patterns; refuse `prompt_injection`.
- **LanguageDetector** - Devanagari regex + `langid`; route to hi/en or refuse `unsupported_language:<x>`.
- **Off-topic** - top-1 dense cosine vs `offtopic_max_top1_sim`; refuse `off_topic_query`.

Output-side (`src/guards/grounding.py`):
- **Retrieval gate** - no passages found => refuse `no_context_found`.
- **GroundingChecker** - lexical token overlap (min 0.15); on failure, optional multilingual NLI (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`) or an LLM judge (`tool_verify`); if still ungrounded, one strict re-answer attempt (`_re_answer`), else refuse `not_grounded`.
- Every answer carries `grounded`, `confidence`, and `sources`.

## 9. Latency Analytics (requirement #4)

- **Target:** RAG loop (embed + retrieve + generate + ground) < 200ms, P50 well under. Chunking is offline; STT is the upstream input stage (network). Per-stage P50/P70/P100 are reported so every component is transparent.
- **Levers:** e5-small ONNX/torch int8, FAISS IP over normalized vectors, `max_tokens=120`, `temperature=0`, index pre-warmed in RAM at boot.
- **Benchmark:** `scripts/bench.py` (or notebook Cell 9) - N queries from `hinval.parquet`, full harness, per-stage timings, writes `benchmarks/latency_report.json` + `latency_report.md` (P50/P70/P100 tables). Notebook uploads the report to the dataset repo.

## 10. Free Hosting

| Platform | Free tier | Verdict |
|---|---|---|
| **HuggingFace Spaces (CPU Basic)** | 2 vCPU / 16GB RAM, public `*.hf.space` URL, secrets, unlimited builds, sleeps after 48h idle | **Chosen** - Gradio + FAISS + local embeddings; Groq/Sarvam via free APIs. |
| Google Colab (free T4) | free GPU, ephemeral sessions | **Chosen** for the index build (notebook). |
| HF Spaces ZeroGPU (A100) | free but quota-capped (~3-8 min GPU/day) | optional, not needed. |
| Streamlit Cloud / Render / Replit | tiny RAM, sleeps | too weak. |
| Vercel / Netlify / Cloudflare | serverless, no Python ML | not suitable. |

**100% free, no subscriptions, no credit card.**

## 11. Keys & Where They Live

| Key | Where to get | Stored in |
|---|---|---|
| `HF_TOKEN` (write) | huggingface.co -> Settings -> Access Tokens | Colab secret (build) + deploy script arg |
| `GROQ_API_KEY` | console.groq.com -> API Keys | Colab secret + Space secret |
| `SARVAM_API_KEY` | sarvam.ai -> dashboard -> API keys | Space secret (optional, enables voice) |

Code never hardcodes keys; everything reads env vars.

## 12. Deployment Steps

```bash
HF_USERNAME=<you> HF_TOKEN=hf_xxx bash scripts/deploy_space.sh   # creates Space + dataset repo, pushes code
# Space Settings -> Variables and secrets:
#   GROQ_API_KEY, SARVAM_API_KEY (optional), INDEX_REPO=<you>/msmarco-xi-index
# Colab: open cloud/build_index_colab.ipynb, set USERNAME + secrets, run all cells
# Demo: https://huggingface.co/spaces/<you>/hi-rag-demo
```

## 13. Repo Structure

```
hh-goa-2026-t2/
|-- plan.md, README.md, requirements.txt, .env.example
|-- app.py                     Gradio app (HF Space entry)
|-- app/api.py                 FastAPI endpoints
|-- cloud/build_index_colab.ipynb  Colab build-and-upload notebook
|-- src/
|   |-- config.py              pydantic-settings (env-driven)
|   |-- models/schemas.py      Pydantic schemas
|   |-- data/                  downloader, normalize, dedupe, parquet_loader, pipeline
|   |-- chunking/              tokenizer, strategies
|   |-- embed/                 embedder ABC, backends (torch/onnx)
|   |-- vector_store/          faiss_store, bm25, fusion, store, download
|   |-- llm/                   gateway (retry/JSON), factory (router)
|   |-- stt/                   sarvam.py (REST)
|   |-- guards/                input_guards, grounding
|   |-- harness/               agent.py, utils.py (retry/circuit breaker)
|   |-- rag.py                 wiring / build_agent
|-- scripts/                   deploy_space.sh, build_index.py, bench.py, smoke_test.py
|-- benchmarks/                latency report output
```

## 14. Milestones / Status

1. ✅ Scaffold, env, requirements
2. ✅ Data layer (parquet loader, normalize, dedupe)
3. ✅ Chunking strategies (fixed/recursive/semantic/doc + metadata)
4. ✅ Embeddings (e5-small, torch/onnx)
5. ✅ Vector store (FAISS + BM25 + RRF + off-topic dense gate)
6. ✅ LLM gateway (Groq + Sarvam router, JSON mode, retries)
7. ✅ STT client (Sarvam, key-gated)
8. ✅ Guardrails (input + grounding)
9. ✅ Harness (RAGAgent, circuit breakers, tracing)
10. ✅ Gradio + FastAPI apps, index-from-Hub boot
11. ✅ Colab notebook (build + upload + bench)
12. ✅ Deploy helper + README
13. ✅ End-to-end verification on a synthetic corpus (hi + en)
14. ⏳ Real index build on Colab, latency report, live demo (needs user keys)

## 15. Risks & Mitigations

- **200ms incl. network STT not guaranteed** -> measure per-stage and report; RAG-loop (non-STT) is the design budget; Sarvam streaming WebSocket (sub-250ms) available later.
- **Groq free rate limits** (1K-14K req/day) -> fine for demo/bench; Sarvam LLM fallback router.
- **Free Space CPU embedding** (~35-120ms/query first call, less warm) -> ONNX int8 optional; index pre-warmed at boot.
- **HF Space sleeps after 48h idle** -> cold start ~30-90s on first visit; acceptable for a submission.
- **Colab RAM on full parquet decode** -> Arrow slice before decode, column selection, `data/index` under /content only.
- **RRF scores are not cosine scores** -> off-topic gate uses raw dense cosine (implemented in `LangIndex.top_dense_score`).
