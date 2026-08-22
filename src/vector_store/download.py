from __future__ import annotations

import os
from pathlib import Path


def download_index(index_repo: str, local_dir: Path, token: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=index_repo,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=token or os.getenv("HF_TOKEN"),
    )
    return local_dir
