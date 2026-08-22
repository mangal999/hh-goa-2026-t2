from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import get_settings
from src.rag import build_agent


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="")
    parser.add_argument("--audio", default="")
    parser.add_argument("--language", default="")
    args = parser.parse_args()

    agent = build_agent(settings)
    print(f"[smoke] index chunks: {agent.index.total_chunks}, languages: {agent.index.languages()}")

    if args.audio:
        resp = agent.ask_voice(args.audio, args.language or None)
    else:
        query = args.query
        if not query:
            query = input("ask: ").strip()
        resp = agent.ask_text(query, args.language or None)

    out = {
        "query": resp.query,
        "answer": resp.answer,
        "refusal": resp.refusal,
        "refusal_reason": resp.refusal_reason,
        "grounded": resp.grounded,
        "confidence": resp.confidence,
        "sources": [{"score": s.score, "text": s.text[:80]} for s in resp.sources],
        "timings_ms": resp.timings,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
