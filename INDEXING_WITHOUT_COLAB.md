# Indexing Without Google Colab — Yes, You Can

**Colab is 100% optional.** It was chosen in `plan.md:5` because it gives a **free T4 GPU** for embedding `multilingual-e5-small` (batch 256 = 5x faster than CPU) and no local RAM pressure. But `scripts/build_index.py` does the exact same pipeline **locally on CPU** (or any GPU machine).

## Option A: Local build (recommended if you have 16GB RAM)

```bash
# 1. Download MSMARCO-XI Hindi parquet (9.7GB decoded, streamed — not loaded fully)
# Option 1: let build_index download via hub
PYTHONPATH=. .venv/bin/python scripts/download_data.py --language hi --split train --limit 5000

# Option 2: manual hf_hub_download
PYTHONPATH=. .venv/bin/python -c "
from huggingface_hub import hf_hub_download
p=hf_hub_download('ai4bharat/MSMARCO-XI','train/hintrain.parquet',repo_type='dataset')
print(p)
"

# 2. Build index locally — choose size:
# smoke=500 docs (~2k chunks, <5ms retrieve, fast for demo)
# dev=5k docs (~25k chunks, realistic)
# full=50k docs (~300k chunks, heavy, needs 4+ GB RAM)
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size smoke --languages hi,en
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size dev --languages hi,en

# Custom limit:
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --limit 10000 --languages hi,en --strategies fixed,recursive,doc

# 3. Verify + benchmark (no Colab needed)
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py --query "What was the Manhattan project?" --language en
PYTHONPATH=. .venv/bin/python scripts/bench.py --n 100 --warmup 10  # uses local data/index if exists
```

**Streaming is RAM-safe:** `src/data/parquet_loader.py:23` uses `pq.ParquetFile.iter_batches(batch_size=1024)` — never loads 778K rows at once (Colab's 9.7GB trap). CPU embedding: ~40ms/query, batch 128 on CPU still fine for smoke/dev.

## Option B: No parquet at all (instant demo)

`scripts/bench.py:240` already auto-creates a **10k synthetic diverse index** if `data/index` is empty. No download, no GPU:

```bash
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 100 --warmup 10
# -> synth:en + synth:hi, P50 3.6ms P100 52ms PASS <200ms
```

Perfect for testing the harness/guardrails/latency without MSMARCO.

## Option C: Other free GPU (if local CPU too slow for 50k)

| Platform | How | Command |
|---|---|---|
| **Kaggle** (free T4 x2, 30h/week) | New Notebook → copy `cloud/build_index_colab.ipynb` cells 1-7 | same as Colab |
| **Lightning AI** (free GPU) | `lightning.ai` studio → `pip install` → run `scripts/build_index.py --size dev` | `python scripts/build_index.py ...` |
| **HF Spaces ZeroGPU** (A100, limited) | Upgrade Space to ZeroGPU → `apt install` → run build in Space | not needed for demo |

## Trade-offs

- **Local CPU vs Colab T4:** `smoke` (500 docs) = 30s CPU vs 10s T4; `dev` (5k) = 5min CPU vs 1min T4; `full` (50k) = 25min CPU vs 6min T4. Still feasible.
- **HF Space CPU 2vCPU/16GB:** can hold `data/index` at boot (`src/rag.py:24` downloads `INDEX_REPO` if set). Build there is slow — prefer upload pre-built index via `hf_hub` `upload_folder` (see `cloud/build_index_colab.ipynb:156`).

## What to change if you skip Colab

- Update `plan.md:5` → note "Local `scripts/build_index.py` is primary; Colab is alternative GPU path"
- `README.md` already shows local dev commands — no change needed
- `cloud/build_index_colab.ipynb` stays as **optional** — don't delete, just don't run

**Want me to switch the docs to local-first?** Tell me and I’ll patch `plan.md` + `README.md` to make `scripts/build_index.py --size smoke/dev` the default and move Colab to an appendix.
