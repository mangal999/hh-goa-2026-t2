from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from src.data.normalize import row_to_document
from src.models.schemas import DocumentRecord

_COLUMNS = [
    "source_lang",
    "target_lang",
    "query",
    "Answer",
    "Eng_Query",
    "Eng_Answer",
    "query_id",
    "query_type",
    "passages",
]


def load_documents_from_parquet(
    path: str | Path, language: str, limit: int | None = None
) -> list[DocumentRecord]:
    # OOM-safe: stream row batches instead of reading the 778K-row row_group at once
    # Colab free 12GB cannot hold full 9.7GB decoded table + Python objects for even slice(0,1000)
    # because read_row_group reads the whole group before slice.
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    docs: list[DocumentRecord] = []
    remaining = limit
    # iter_batches streams without loading full row_group
    batch_size = 1024
    if limit is not None and limit < batch_size:
        batch_size = limit
    for batch in pf.iter_batches(batch_size=batch_size, columns=_COLUMNS):
        # batch is RecordBatch; convert only this batch
        rows = batch.to_pylist()
        for row in rows:
            doc = row_to_document(row, language)
            if doc.passages:
                docs.append(doc)
                if remaining is not None:
                    remaining -= 1
                    if remaining == 0:
                        return docs
        # if we filled limit, return
        if remaining is not None and remaining <= 0:
            break
    return docs