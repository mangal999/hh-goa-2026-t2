from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.config import get_settings
from src.data.downloader import download_subset
from src.data.normalize import load_documents

DEFAULT_LIMITS = {"smoke": 500, "dev": 5_000, "full": 50_000}


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", default="hi")
    parser.add_argument("--split", default="train")
    parser.add_argument("--size", choices=DEFAULT_LIMITS.keys(), default="smoke")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    limit = args.limit or DEFAULT_LIMITS[args.size]
    out_dir = Path("data/raw")
    out_path = out_dir / f"{args.language}_{args.split}_{limit}.jsonl"

    t0 = time.perf_counter()
    download_subset(args.language, args.split, limit, out_path)
    docs = load_documents(out_path, args.language)
    elapsed = time.perf_counter() - t0

    selected = sum(1 for d in docs for p in d.passages if p.is_selected)
    total = sum(len(d.passages) for d in docs)
    print(json.dumps({
        "rows": len(docs),
        "total_passages": total,
        "selected_passages": selected,
        "path": str(out_path),
        "elapsed_s": round(elapsed, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
