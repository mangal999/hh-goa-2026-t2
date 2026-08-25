# Fix: ❌ Refusal Reason: no_index_for_language

`src/vector_store/store.py` + `src/harness/agent.py:147` returns this when `IndexStore.get(language)` is None — i.e. `data/index/<lang>/index.faiss` does not exist and `INDEX_REPO` is empty.

You saw:
```json
{ "normalize_ms": 0.03, "input_guard_ms": 0.07, "language_ms": 0.006, "embed_ms": 64, "post_stt_total_ms": 64 }
```
No `retrieve_ms` / `grounding` → failed before retrieval.

## Check what is loaded

```bash
curl http://localhost:7860/health
# -> {"status":"ok","chunks":0,"languages":[]}  = empty
# want: {"chunks":10000,"languages":["en","hi"]}

ls -lh data/index/
# should have en/index.faiss + en/index.jsonl and hi/...
```

## Fix — pick one:

### A. Instant synthetic (no download, 10s, for demo)
`scripts/bench.py` auto-creates synthetic if empty, but `app.py` does not. Create it manually once:

```bash
PYTHONPATH=. .venv/bin/python -c "
from src.config import Settings
from src.rag import build_agent
from scripts.bench import build_synthetic_index
s=Settings(languages='hi,en')
agent=build_agent(s)
if agent.index.total_chunks==0:
    # 2k chunks fast, 10k realistic
    agent.index = build_synthetic_index(agent, n_chunks=4000, languages=['en','hi'])
    from pathlib import Path
    from src.data.pipeline import save_language_index
    import numpy as np
    # save so app.py finds it next restart (optional)
    # synthetic save: reuse vectors from store
    for lang in ['en','hi']:
        idx=agent.index.get(lang).faiss
        Path('data/index/'+lang).mkdir(parents=True, exist_ok=True)
        import faiss
        faiss.write_index(idx.index, f'data/index/{lang}/index.faiss')
        # jsonl already in idx._chunks — dump:
        open(f'data/index/{lang}/index.jsonl','w').write('\n'.join(c.model_dump_json() for c in idx.chunks()))
    print('saved synthetic to data/index')
"
# restart app:
PYTHONPATH=. .venv/bin/python app.py
```

Simpler: just use bench to generate and reuse its logic — run once:
```bash
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 1 --warmup 0 --out /tmp/x.json
# bench prints "building synthetic 10k" and saves traces; now data/index still empty
# For app, either keep synthetic in memory (above) or build real via B/C
```

### B. Real index locally (smoke, 500 docs, ~2k chunks, 30s CPU)

```bash
# download parquet if not present
PYTHONPATH=. .venv/bin/python scripts/download_data.py --language hi --split train --limit 500

# build smoke index for hi+en
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size smoke --languages hi,en

ls -lh data/index/hi/ data/index/en/  # must exist
PYTHONPATH=. .venv/bin/python app.py  # now /health shows chunks
```

`scripts/build_index.py:11` sizes: `smoke=500`, `dev=5k`, `full=50k`. Start with `smoke`.

### C. Use HF dataset (cloud, no local RAM)

If you already uploaded via `cloud/build_index_colab.ipynb:156`:
```bash
# .env
INDEX_REPO=yourname/msmarco-xi-index
# restart app -> src/rag.py:22 snapshot_downloads the repo to data/index
PYTHONPATH=. .venv/bin/python app.py
```

## For demo now (fastest)
Use **Text tab** with `language` override:
- If `data/index` only has `en`, set `Language override = en` and query in English.
- If you built synthetic `en,hi`, leave blank (auto-detect `src/guards/input_guards.py:26`).

After fix, refusal disappears and you get `✅ Answer + Grounded:true + sources + retrieve_ms ~3ms`.
