from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

from src.config import get_settings
from src.rag import build_agent


def percentiles(values: list[float], ps: list[float]) -> dict[str, float]:
    if not values:
        return {f"p{int(p)}": 0.0 for p in ps}
    ordered = sorted(values)
    n = len(ordered)
    out = {}
    for p in ps:
        # guide 14.4: sort and calculate — P100 is max. Use ceil-like index.
        idx = min(n - 1, int((p / 100.0) * n)) if p < 100 else n - 1
        # For P100 exactly max
        if p == 100:
            idx = n - 1
        out[f"p{int(p)}"] = round(ordered[idx], 2)
    return out


def run_bench(agent, queries: list[str], warmup_n: int = 10) -> dict:
    # 14.2 Warm-up: 10-20 queries not counted
    warmup = min(warmup_n, len(queries))
    for q in queries[:warmup]:
        try:
            agent.ask_text(q)
        except Exception:
            pass

    bench_queries = queries[warmup:] if len(queries) > warmup else queries
    # Also call agent warmup (embed + index)
    try:
        agent.warmup(bench_queries[:2])
    except Exception:
        pass

    stages: dict[str, list[float]] = {}
    total: list[float] = []
    post_stt_total: list[float] = []
    refused = 0
    grounded = 0
    traces: list[dict] = []

    for q in bench_queries:
        t0 = time.perf_counter()
        resp = agent.ask_text(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        total.append(elapsed_ms)
        # guide uses post_stt_total_ms as primary metric (Section 13.1)
        pst = resp.timings.get("post_stt_total_ms", elapsed_ms)
        post_stt_total.append(pst)
        if resp.refusal:
            refused += 1
        if resp.grounded:
            grounded += 1
        for stage, ms in resp.timings.items():
            stages.setdefault(stage, []).append(ms)
        traces.append(
            {
                "query": q[:120],
                "total_ms": round(elapsed_ms, 2),
                "post_stt_total_ms": round(pst, 2),
                "refusal": resp.refusal,
                "refusal_reason": resp.refusal_reason,
                "grounded": resp.grounded,
                "timings": {k: round(v, 2) for k, v in resp.timings.items()},
                "answer": resp.answer[:120],
            }
        )

    # P50/P70/P100 required, plus P90/P95/P99 for deeper view (guide 14.4)
    ps = [50, 70, 90, 95, 99, 100]
    report = {
        "n": len(bench_queries),
        "warmup": warmup,
        "total_ms": percentiles(total, ps),
        "post_stt_total_ms": percentiles(post_stt_total, ps),
        "stages_ms": {k: percentiles(v, ps) for k, v in stages.items()},
        "refused": refused,
        "refusal_rate": round(refused / max(1, len(bench_queries)), 3),
        "grounded_rate": round(grounded / max(1, len(bench_queries) - refused), 3) if bench_queries else 0.0,
        "hardware": {
            "cpu": platform.processor() or platform.machine(),
            "system": platform.system(),
            "release": platform.release(),
            "python": platform.python_version(),
        },
        "config": {
            "retrieval_top_k": agent.settings.retrieval_top_k,
            "rag_mode": agent.settings.rag_mode,
            "use_llm": agent.settings.use_llm,
            "bm25_enabled": agent.settings.bm25_enabled,
            "parallel_retrieval": agent.settings.parallel_retrieval,
            "embedding_cache_size": agent.settings.embedding_cache_size,
            "embed_model": agent.settings.embed_model,
            "languages": agent.settings.languages,
        },
        "measuring": "post_STT RAG loop (embed + retrieve + grounding + answer). STT measured separately as stt_ms if voice queries.",
    }
    return {"report": report, "traces": traces}


def load_queries(parquet_path: Path, language: str, limit: int) -> list[str]:
    from src.data.parquet_loader import load_documents_from_parquet

    docs = load_documents_from_parquet(parquet_path, language, limit * 10)
    queries: list[str] = []
    for d in docs:
        q = d.eng_query or d.query
        if q:
            queries.append(q)
        if len(queries) >= limit:
            break
    return queries


def build_synthetic_index(agent, n_chunks: int = 20000, languages: list[str] | None = None):
    """Build a synthetic diverse index so latency numbers are not artificially low (0 chunks)."""
    import numpy as np
    import random

    from src.models.schemas import Chunk
    from src.vector_store.faiss_store import FaissIndex
    from src.vector_store.store import IndexStore

    topics = [
        "Manhattan project nuclear weapons immediate impact success was the creation of atomic bomb",
        "photosynthesis is process by which plants make food using sunlight and chlorophyll",
        "quantum entanglement is phenomenon where particles remain correlated across distance",
        "Prime Minister of India is Narendra Modi leading government in New Delhi",
        "climate change is caused by greenhouse gases and carbon emissions from fossil fuels",
        "biryani is a layered rice dish with spices meat and saffron cooked dum style",
        "capital of Maharashtra is Mumbai former Bombay financial capital of India",
        "Maratha empire was founded by Chhatrapati Shivaji Maharaj and expanded across India",
        "FAISS is Facebook AI Similarity Search for fast vector nearest neighbor retrieval",
        "HNSW is Hierarchical Navigable Small World graph for approximate nearest neighbor search",
        "मैनहट्टन परियोजना परमाणु बम बनाने का कार्यक्रम था जिसका प्रभाव द्वितीय विश्व युद्ध पर पड़ा",
        "प्रकाश संश्लेषण पौधों द्वारा सूर्य के प्रकाश से भोजन बनाने की प्रक्रिया है",
        "भारत के प्रधानमंत्री नरेंद्र मोदी हैं और राजधानी नई दिल्ली है",
        "बिरयानी चावल और मांस से बना एक प्रसिद्ध व्यंजन है",
        "महाराष्ट्र की राजधानी मुंबई है जिसे बॉम्बे भी कहा जाता है",
    ]
    languages = languages or ["en"]
    store = IndexStore()
    embedder = agent.embedder
    # generate chunks per language
    for lang in languages:
        chunks: list[Chunk] = []
        for i in range(n_chunks // len(languages)):
            topic = random.choice(topics)
            txt = f"{topic} document {i} " + " ".join(random.choices(["lorem","ipsum","dolor","sit","amet"], k=5))
            chunks.append(
                Chunk(
                    chunk_id=f"synth:{lang}:{i}",
                    passage_id=f"p:{lang}:{i}",
                    text=txt,
                    language=lang,
                    is_selected=1 if i % 10 == 0 else 0,
                    strategy="synthetic",
                )
            )
        # embed in batches — bypass query cache to keep it clean for RAG queries
        texts = [c.text for c in chunks]
        # batch to avoid OOM
        vecs = []
        batch = 256
        # use inner if cached
        inner_enc = embedder.encode_uncached if hasattr(embedder, "encode_uncached") else embedder.encode
        for j in range(0, len(texts), batch):
            vecs.append(inner_enc(texts[j:j+batch]))
        # clear query cache pollution from synthetic docs (keep only query hits)
        if hasattr(embedder, "clear"):
            embedder.clear()
        vectors = np.concatenate(vecs, axis=0)
        idx = FaissIndex(chunks)
        idx.build(vectors)
        store.add(lang, idx)
    return store


def synthetic_queries(n: int) -> list[str]:
    base = [
        "What was the immediate impact of the success of the Manhattan project?",
        "मैनहट्टन परियोजना की सफलता का तात्कालिक प्रभाव क्या था?",
        "What is photosynthesis?",
        "प्रकाश संश्लेषण क्या है?",
        "Explain quantum entanglement in simple terms",
        "Who is the Prime Minister of India?",
        "भारत के प्रधानमंत्री कौन हैं?",
        "What causes climate change?",
        "How to make biryani?",
        "बिरयानी कैसे बनाते हैं?",
        "What is the capital of Maharashtra?",
        "महाराष्ट्र की राजधानी क्या है?",
        "Tell me about the history of Maratha empire",
        "What is FAISS used for?",
        "How does HNSW indexing work?",
    ]
    out = []
    for i in range(n):
        out.append(base[i % len(base)])
    return out


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Latency benchmark — guide Section 14")
    parser.add_argument("--parquet", default="data/raw/hinval.parquet")
    parser.add_argument("--language", default="hi")
    parser.add_argument("--n", type=int, default=100, help="number of measured queries (excluding warmup)")
    parser.add_argument("--warmup", type=int, default=10, help="warmup queries not counted")
    parser.add_argument("--out", default="benchmarks/latency_report.json")
    parser.add_argument("--markdown", default="benchmarks/latency_report.md")
    parser.add_argument("--synthetic", action="store_true", help="use synthetic queries if parquet missing")
    args = parser.parse_args()

    if args.synthetic or not Path(args.parquet).exists():
        if not Path(args.parquet).exists():
            print(f"[bench] parquet not found at {args.parquet}, using synthetic queries", file=sys.stderr)
        queries = synthetic_queries(args.n + args.warmup)
    else:
        queries = load_queries(Path(args.parquet), args.language, args.n + args.warmup)
        if not queries:
            print("no queries loaded (need parquet or --synthetic)", file=sys.stderr)
            sys.exit(1)
        # ensure we have enough
        if len(queries) < args.n + args.warmup:
            queries += synthetic_queries(args.n + args.warmup - len(queries))

    agent = build_agent(settings)
    # If no index, build a synthetic one so benchmark is realistic (diverse docs)
    if agent.index.total_chunks == 0:
        # 10k chunks (5k per lang) gives realistic BM25/FAISS latency without OOM on free CPU
        print("[bench] no index found — building synthetic 10k-chunk index for realistic latency measurement", file=sys.stderr)
        agent.index = build_synthetic_index(agent, n_chunks=10000, languages=["en", "hi"])
        # re-warm
        try:
            agent.index.warmup()
        except Exception:
            pass
    print(f"[bench] index: {agent.index.total_chunks} chunks in {agent.index.languages()}")
    print(f"[bench] mode: {settings.rag_mode} use_llm={settings.use_llm} parallel={settings.parallel_retrieval} bm25={settings.bm25_enabled}")
    print(f"[bench] warmup={args.warmup} n={args.n} (total queries {len(queries)})")
    print(f"[bench] embed cache: size={settings.embedding_cache_size}")

    result = run_bench(agent, queries, warmup_n=args.warmup)
    report, traces = result["report"], result["traces"]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    # also save traces separately for detailed view
    trace_path = out_path.with_name(out_path.stem + "_traces.jsonl")
    with trace_path.open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    write_markdown(report, Path(args.markdown))

    print(json.dumps(report, indent=2, ensure_ascii=False))
    # quick pass/fail per guide 13.3 hard target <200ms P100 post-STT
    p100 = report["post_stt_total_ms"].get("p100", 0)
    p50 = report["post_stt_total_ms"].get("p50", 0)
    print(f"\n[bench] P50 post-STT: {p50}ms  P100 post-STT: {p100}ms  (target <200ms)")
    if p100 < 200:
        print("[bench] PASS: P100 < 200ms")
    else:
        print("[bench] FAIL: P100 >= 200ms — see report for stage breakdown")
        # still exit 0 for CI; user can check report
    # cache stats if available
    try:
        inner = agent.embedder
        # CachedEmbedder wraps inner
        if hasattr(inner, "hits"):
            print(f"[bench] embedding cache: hits={inner.hits} misses={inner.misses}")
    except Exception:
        pass


def write_markdown(report: dict, path: Path) -> None:
    lines = [
        "# Latency Report",
        "",
        f"- Queries measured: **{report['n']}** (warmup {report.get('warmup', 0)} excluded)",
        f"- Refusal rate: **{report['refusal_rate']}**",
        f"- Grounded rate (answered): **{report['grounded_rate']}**",
        f"- Hardware: {report.get('hardware', {}).get('cpu')} / {report.get('hardware', {}).get('system')} {report.get('hardware', {}).get('release')}  Python {report.get('hardware', {}).get('python')}",
        f"- Config: {json.dumps(report.get('config', {}), ensure_ascii=False)}",
        f"- Measuring: {report.get('measuring','')}",
        "",
        "## End-to-end (post-STT RAG loop)",
        "",
        "| Metric | ms |",
        "|---|---|",
    ]
    for k, v in report["post_stt_total_ms"].items():
        lines.append(f"| {k.upper()} | {v} |")
    lines += ["", "## Per-stage latency (ms)", "", "| Stage | P50 | P70 | P90 | P95 | P99 | P100 |", "|---|---|---|---|---|---|---|"]
    for stage, per in report["stages_ms"].items():
        lines.append(f"| {stage} | {per.get('p50',0)} | {per.get('p70',0)} | {per.get('p90',0)} | {per.get('p95',0)} | {per.get('p99',0)} | {per.get('p100',0)} |")
    # also total wall time for reference
    lines += ["", "## Wall total (including overhead)", "", "| Metric | ms |", "|---|---|"]
    for k, v in report["total_ms"].items():
        lines.append(f"| {k.upper()} | {v} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
