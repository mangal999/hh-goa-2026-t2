# Colab Indexing for Hindi + English + Demo + Latency Report (copy-selectable)

## 0. One-time deploy (local terminal)

```bash
HF_USERNAME=your_hf_username HF_TOKEN=hf_xxxxxxxxxxxxxxxxxx bash scripts/deploy_space.sh
# -> creates huggingface.co/spaces/<you>/hi-rag-demo (Gradio) + <you>/msmarco-xi-index (dataset)
```

Check:
```bash
ls -lh cloud/build_index_colab.ipynb
cat .env.example
```

## 1. Open Colab

```
https://colab.research.google.com -> Upload -> cloud/build_index_colab.ipynb
Runtime -> Change runtime type -> T4 GPU
```

Colab -> Left panel -> Secrets (key icon) -> Add:
```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxx  # write scope, huggingface.co/settings/tokens
GROQ_API_KEY=gsk_yyyyyyyyyyyy   # console.groq.com -> free
```

## 2. Run notebook cells (all copy-selectable, edit USERNAME once)

### Cell 1 - deps
```bash
!pip -q install sentence-transformers faiss-cpu rank-bm25 pydantic pydantic-settings httpx langid huggingface_hub pyarrow
```

### Cell 2 - identity (EDIT USERNAME)
```python
USERNAME = "your_hf_username"      # <-- EDIT
SPACE = "hi-rag-demo"
INDEX_DATASET = f"{USERNAME}/msmarco-xi-index"
```

### Cell 3 - clone source
```bash
repo_url = f"https://{USERNAME}:{HF_TOKEN}@huggingface.co/spaces/{USERNAME}/{SPACE}"
!rm -rf repo
!git clone -q {repo_url} repo
```

### Cell 4 - download parquet (hi train + val)
```python
from huggingface_hub import hf_hub_download
train_pq = hf_hub_download("ai4bharat/MSMARCO-XI", "train/hintrain.parquet", repo_type="dataset")
val_pq   = hf_hub_download("ai4bharat/MSMARCO-XI", "validation/hinval.parquet", repo_type="dataset")
```

### Cell 5 - load docs (HI+EN uses same parquet)
```python
from src.data.parquet_loader import load_documents_from_parquet
LIMIT = 10000  # 10k = ~60-80k chunks, <200ms FlatIP; smoke=500, dev=5k, full=50k
docs = load_documents_from_parquet(train_pq, "hi", LIMIT)
# docs contains both hi (Translated_passages) + en (English_passages) via src/data/pipeline.py:17 build_corpus
```

### Cell 6 - CHUNK + EMBED + BUILD FAISS for hi AND en (key cell)
```python
from src.embed import build_embedder
from src.config import ChunkConfig
from src.data.pipeline import build_language_index, save_language_index
STRATEGIES = ["fixed", "recursive", "doc"]   # add "semantic" if you want slower but more diverse
TARGETS = ["hi", "en"]                        # <-- Hindi + English
OUT = Path("/content/data/index")
embedder = build_embedder(get_settings())     # uses T4 CUDA, batch 256
config = ChunkConfig()
for lang in TARGETS:
    chunks, vecs = build_language_index(docs, lang, "hi", STRATEGIES, embedder, config, max_passages=100_000, embed_batch=256)
    save_language_index(OUT, lang, chunks, vecs)
```

### Cell 7 - upload to HF dataset
```python
from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
api.create_repo(repo_id=INDEX_DATASET, repo_type="dataset", exist_ok=True)
api.upload_folder(repo_id=INDEX_DATASET, repo_type="dataset", folder_path=str(OUT), path_in_repo=".")
```

### Cell 8 - smoke test (proves hi + en work)
```python
from src.vector_store.store import IndexStore
from src.rag import build_agent
store = IndexStore(); store.load(OUT)
agent = build_agent(get_settings(), index_store=store)
for q in ["What was the immediate impact of the Manhattan project?", "महाराष्ट्र की राजधानी क्या है?", "What is photosynthesis?"]:
    r=agent.ask_text(q); print(q, "->", r.refusal, r.answer[:80], r.timings)
```

### Cell 9 - latency report P50/P70/P100 (guide 14)
```python
# uses validation parquet, 50 queries, warmup excluded
import json
val_docs = load_documents_from_parquet(val_pq, "hi", 2000)
queries = [(d.eng_query or d.query) for d in val_docs][:50]
# run harness (see scripts/bench.py:30 run_bench for same logic)
# prints benchmarks/latency_report.json + uploads to INDEX_DATASET/latency_report.json
```

## 3. Wire Space for demo

```
huggingface.co/spaces/<you>/hi-rag-demo -> Settings -> Variables and secrets
GROQ_API_KEY=gsk_...
SARVAM_API_KEY=sk_...   # optional, enables Voice tab
INDEX_REPO=yourname/msmarco-xi-index
```

Factory reboot Space -> logs show `downloading snapshot` (`src/rag.py:22`) -> `https://huggingface.co/spaces/<you>/hi-rag-demo`

## 4. Demo (Space URL, no local needed)

```
Voice tab -> microphone -> "मैनहट्टन परियोजना क्या है?" -> transcript -> answer + grounded + latency
Text tab -> "What was the Manhattan project?" -> en index
Text tab -> "बिरयानी कैसे बनाते हैं?" -> hi index
Check /health: https://<you>.hf.space/health -> {"chunks":~70000,"languages":["en","hi"]}
```

## 5. Latency report for submission

### From Colab (already uploaded):
```
https://huggingface.co/datasets/<you>/msmarco-xi-index/blob/main/latency_report.json
```

### Locally (reproduce without Colab, synthetic fallback if no parquet):
```bash
PYTHONPATH=. .venv/bin/python scripts/bench.py --n 100 --warmup 10 --out benchmarks/latency_report.json --markdown benchmarks/latency_report.md
cat benchmarks/latency_report.json
cat benchmarks/latency_report.md
ls -lh benchmarks/latency_report*.json*
```

For synthetic only (no parquet download):
```bash
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 100 --warmup 10
```

Report contains (guide 14.4): `post_stt_total_ms {p50,p70,p90,p95,p99,p100}`, `stages_ms` per stage, `hardware`, `config`, `n/warmup`. Show P50/P70/P100 in README video — target P100 <200ms (`src/harness/agent.py:130` timings).

## 6. Switch language in demo

```
Text tab Language override: hi -> forces hi index, en -> en index, blank -> auto (Devanagari regex -> hi else en) src/guards/input_guards.py:26
```

## 7. Change size later

```
LIMIT = 500   # smoke fast
LIMIT = 5000  # dev
LIMIT = 50000 # full (~300k chunks, needs HNSW src/vector_store/faiss_store.py:23)
Rerun cells 5-7-8-9
```

