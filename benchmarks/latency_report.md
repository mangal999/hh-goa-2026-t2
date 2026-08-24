# Latency Report

- Queries measured: **10** (warmup 2 excluded)
- Refusal rate: **0.0**
- Grounded rate (answered): **1.0**
- Hardware: x86_64 / Linux 6.8.0-137-generic  Python 3.12.3
- Config: {"retrieval_top_k": 5, "rag_mode": "extractive", "use_llm": false, "bm25_enabled": true, "parallel_retrieval": true, "embedding_cache_size": 2048, "embed_model": "intfloat/multilingual-e5-small", "languages": "hi,en"}
- Measuring: post_STT RAG loop (embed + retrieve + grounding + answer). STT measured separately as stt_ms if voice queries.

## End-to-end (post-STT RAG loop)

| Metric | ms |
|---|---|
| P50 | 43.31 |
| P70 | 47.78 |
| P90 | 56.91 |
| P95 | 56.91 |
| P99 | 56.91 |
| P100 | 56.91 |

## Per-stage latency (ms)

| Stage | P50 | P70 | P90 | P95 | P99 | P100 |
|---|---|---|---|---|---|---|
| normalize_ms | 0.03 | 0.04 | 0.07 | 0.07 | 0.07 | 0.07 |
| input_guard_ms | 0.04 | 0.05 | 0.06 | 0.06 | 0.06 | 0.06 |
| language_ms | 0.0 | 0.0 | 0.01 | 0.01 | 0.01 | 0.01 |
| embed_ms | 40.39 | 41.35 | 44.87 | 44.87 | 44.87 | 44.87 |
| vector_ms | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| retrieve_ms | 3.61 | 8.09 | 12.26 | 12.26 | 12.26 | 12.26 |
| fusion_ms | 0.16 | 0.16 | 0.17 | 0.17 | 0.17 | 0.17 |
| answer_ms | 0.03 | 0.03 | 0.05 | 0.05 | 0.05 | 0.05 |
| grounding_ms | 0.15 | 0.18 | 0.31 | 0.31 | 0.31 | 0.31 |
| post_stt_total_ms | 43.31 | 47.78 | 56.91 | 56.91 | 56.91 | 56.91 |

## Wall total (including overhead)

| Metric | ms |
|---|---|
| P50 | 43.37 |
| P70 | 47.86 |
| P90 | 56.98 |
| P95 | 56.98 |
| P99 | 56.98 |
| P100 | 56.98 |
