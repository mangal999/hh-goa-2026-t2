from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "ai4bharat/MSMARCO-XI"

_LANG_TO_TOKEN = {
    "as": "asm", "bn": "ben", "gu": "guj", "hi": "hin", "kn": "kan", "ml": "mal",
    "mr": "mar", "ne": "nep", "or": "ori", "pa": "pan", "sa": "san", "ta": "tam",
    "te": "tel", "ur": "urd",
}
_LANG_TO_TOKEN["en"] = "eng"


def stream_rows(language: str, split: str, limit: int):
    token = _LANG_TO_TOKEN.get(language, language)
    ds = load_dataset(DATASET_ID, split=split, streaming=True)
    emitted = 0
    for row in ds:
        target = str(row.get("target_lang", ""))
        if target.startswith(token):
            yield row
            emitted += 1
            if emitted >= limit:
                break


def download_subset(language: str, split: str, limit: int, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path
    with out_path.open("w", encoding="utf-8") as f:
        for row in stream_rows(language, split, limit):
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return out_path
