from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.config import ChunkConfig, get_settings
from src.data.pipeline import build_language_index, save_language_index
from src.data.parquet_loader import load_documents_from_parquet

SIZES = {"smoke": 500, "dev": 5_000, "full": 50_000}


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="data/raw/hi_train.parquet")
    parser.add_argument("--source-lang", default="hi")
    parser.add_argument("--size", choices=SIZES.keys(), default="smoke")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-passages", type=int, default=100_000)
    parser.add_argument("--languages", default="hi,en")
    parser.add_argument("--strategies", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    limit = args.limit or SIZES[args.size]
    strategies = [s.strip() for s in (args.strategies or settings.chunk_strategies).split(",") if s.strip()]
    targets = [l.strip() for l in args.languages.split(",") if l.strip()]
    out_dir = Path(args.out) if args.out else settings.index_dir

    docs = load_documents_from_parquet(args.parquet, args.source_lang, limit)
    print(f"[build] loaded {len(docs)} docs from {args.parquet}")

    from src.embed import build_embedder

    embedder = build_embedder(settings)
    config = ChunkConfig()
    for target in targets:
        t0 = time.perf_counter()
        chunks, vectors = build_language_index(
            docs,
            target,
            args.source_lang,
            strategies,
            embedder,
            config,
            args.max_passages,
            settings.embed_batch_size,
        )
        if not chunks:
            print(f"[build] no chunks for {target}; skipping")
            continue
        save_language_index(out_dir, target, chunks, vectors)
        print(
            f"[build] {target}: {len(chunks)} chunks, dim={vectors.shape[1]}, "
            f"saved to {out_dir / target} in {time.perf_counter() - t0:.1f}s"
        )


if __name__ == "__main__":
    main()
