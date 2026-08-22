from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.models.schemas import DocumentRecord, PassageRecord

_CLEAN_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    if not text:
        return ""
    return _CLEAN_RE.sub(" ", text).strip()


def row_to_document(row: dict, language: str) -> DocumentRecord:
    passages = row.get("passages", {}) or {}
    eng_passages = passages.get("English_passages") or []
    trans_passages = passages.get("Translated_passages") or []
    is_selected = passages.get("is_selected") or []
    urls = passages.get("url") or [""] * len(trans_passages)
    titles = passages.get("url_title") or [""] * len(trans_passages)

    recs: list[PassageRecord] = []
    for i, text in enumerate(trans_passages):
        if not text or not str(text).strip():
            continue
        selected = 1 if (i < len(is_selected) and is_selected[i] == 1) else 0
        recs.append(
            PassageRecord(
                passage_id=f"{row.get('query_id', 'q')}:{i}",
                text=_clean(str(text)),
                eng_text=_clean(str(eng_passages[i])) if i < len(eng_passages) else "",
                is_selected=selected,
                url=str(urls[i]) if i < len(urls) and urls[i] else None,
                title=str(titles[i]) if i < len(titles) and titles[i] else None,
                language=language,
            )
        )

    return DocumentRecord(
        query_id=str(row.get("query_id", "")),
        query=_clean(str(row.get("query", ""))),
        eng_query=_clean(str(row.get("Eng_Query", ""))),
        answer=_clean(str(row.get("Answer", "") or row.get("answers", ""))),
        eng_answer=_clean(str(row.get("Eng_Answer", ""))),
        query_type=str(row.get("query_type", "UNKNOWN")),
        target_lang=str(row.get("target_lang", language)),
        source_lang=str(row.get("source_lang", "eng_Latn")),
        passages=recs,
    )


def load_documents(jsonl_path: Path, language: str) -> list[DocumentRecord]:
    docs: list[DocumentRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc = row_to_document(row, language)
            if doc.passages:
                docs.append(doc)
    return docs


def dedupe_passages(docs: list[DocumentRecord]) -> list[PassageRecord]:
    seen: dict[str, PassageRecord] = {}
    for doc in docs:
        for p in doc.passages:
            if not p.text:
                continue
            key = hashlib.md5(p.text.encode("utf-8")).hexdigest()
            if key in seen:
                continue
            seen[key] = p
    return list(seen.values())


def dedupe_passage_records(records: list[PassageRecord]) -> list[PassageRecord]:
    seen: dict[str, PassageRecord] = {}
    out: list[PassageRecord] = []
    for p in records:
        if not p.text:
            continue
        key = hashlib.md5(p.text.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen[key] = p
        out.append(p)
    return out
