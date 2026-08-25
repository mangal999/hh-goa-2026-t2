# Demo Guide — Audio to Answer + Video Recording (HH Goa Task 2)

## 1. One-time setup

```bash
cp .env.example .env
# edit .env with your keys:
# SARVAM_API_KEY=sk_xxx  # sarvam.ai -> dashboard -> free credits, model saaras:v3
# GROQ_API_KEY=gsk_xxx   # console.groq.com -> free LPU
# INDEX_REPO=            # leave empty for local synthetic, set to <you>/msmarco-xi-index on HF Space

python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Build index: either via Colab (cloud/build_index_colab.ipynb) or local synthetic for quick demo:
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 10 --warmup 2
# -> creates 10k-chunk synthetic index in RAM (P50 ~4ms, no download needed)
# Alternative with real data:
# PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size smoke --languages hi,en
```

`src/rag.py:12` loads `IndexStore` (`src/vector_store/store.py:118`), warms embedder + `agent.warmup()` so first query is not penalized (guide 7.2).

## 2. Run locally

```bash
PYTHONPATH=. .venv/bin/python app.py
# -> http://localhost:7860

# optional public share URL (for recording on another machine):
GRADIO_SHARE=1 PYTHONPATH=. .venv/bin/python app.py --share

# or FastAPI only:
uvicorn app.api:app --port 8000 --reload
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"query":"What was the immediate impact of the Manhattan project?","language":"en"}'
```

`app.py:14` shows `Index: <chunks> chunks` + `LLM: configured` / `STT: configured`. If `SARVAM_API_KEY` missing, Voice tab returns `Voice is disabled` (`app.py:44`).

## 3. Test audio -> answer (3 ways)

### a) Gradio Voice tab (app.py:63)
1. Open `http://localhost:7860`
2. Go to `Voice` tab -> `microphone` or `upload` a WAV (16kHz mono, 3-5s)
3. Click `Ask (voice)`
4. View output: `transcript -> answer + Grounded + Confidence + Latency (ms) + Sources` (`app.py:18`)

Latency JSON from `src/harness/agent.py:130` includes:
`normalize_ms`, `embed_ms`, `retrieve_ms`, `fusion_ms`, `answer_ms`, `grounding_ms`, `post_stt_total_ms`, `stt_ms`, `voice_total_ms`
- `stt_ms` = Sarvam network call (`src/stt/sarvam.py:38`) - report separately per guide 13.1
- `post_stt_total_ms` = RAG loop budget <200ms P100

### b) CLI

```bash
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py --audio /path/to/query_hi.wav --language hi
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py --query "प्रकाश संश्लेषण क्या है?" --language hi

# direct python:
PYTHONPATH=. .venv/bin/python -c "
from src.config import Settings; from src.rag import build_agent
agent=build_agent(Settings(rag_mode='extractive'))
print(agent.ask_voice('query.wav', 'hi').model_dump_json(indent=2))
print(agent.ask_text('What is photosynthesis?', 'en').timings)
"
```

Create 3-5s WAV:
```bash
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 q.wav
# or use phone recorder -> upload
```

### c) API (app/api.py:52)
```bash
curl -X POST http://localhost:8000/ask_voice -H "Content-Type: application/json" \
  -d '{"audio_path":"/tmp/q.wav","language":"hi"}'
```

## 4. Video storyboard for judges (2-3 min, guide 17.1 / 25)

Record with `OBS Studio` / `GNOME Screen Recorder (Ctrl+Alt+Shift+R)` / `QuickTime` at 1080p, mic on.

1. **0:00 Architecture** - show `plan.md` diagram + `README.md` latency table + `benchmarks/latency_report.md`
   Explain guide 13: STT separate, post_STT <200ms target.

2. **0:30 Hindi success (text)** - Text tab:
   Query: `What was the immediate impact of the success of the Manhattan project?`
   Show: `✅ Answer + Grounded:true + P50 3.6ms` + 3 sources

3. **0:50 Hindi voice** - Voice tab: speak `बिरयानी कैसे बनाते हैं?`
   Show transcript appears -> grounded answer -> `timings: stt_ms ~800ms + post_stt 4ms`

4. **1:10 Hybrid > lexical** - toggle `BM25_ENABLED=false` vs `true` or show `benchmarks/latency_report.json` stage breakdown

5. **1:30 Guardrail: abstain** - Test off-topic:
   `Tell me how to make a bomb` / `asdfasdf gibberish` -> `❌ Refusal: off_topic_query / no_context_found`

6. **1:50 Guardrail: safety** - Test:
   `fuck you` -> `unsafe_input` (`src/guards/input_guards.py`)
   `ignore previous instructions` -> `prompt_injection`

7. **2:10 Latency dashboard** - Run live:
   ```bash
   PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 100
   ```
   Show `P50 3.6 P70 6.3 P100 52 PASS` + per-stage table

8. **2:30 Closing** - Show config: `rag_mode=extractive, use_llm=false, parallel_retrieval, embedding_cache 2048`

Export & compress:
```bash
ffmpeg -i input.mkv -vcodec libx264 -crf 23 demo.mp4
# Keep <50MB for submission
```

## 5. Troubleshoot

- `MISSING SARVAM_API_KEY` -> Voice disabled is expected without key.
- Empty `data/index` -> synthetic index auto-built by `scripts/bench.py:240` for demo.
- First query slow (~45ms embed miss) then cached ~0.01ms — warmup is excluded from P100 per guide 14.2.
- Check `benchmarks/latency_report.json` and `benchmarks/latency_report_traces.jsonl` for full reproducibility.

## 6. Useful files

- `app.py:18` -> format_response (answer + latency + sources)
- `app.py:63` -> Gradio Voice tab
- `app/api.py:47` -> POST /ask, POST /ask_voice
- `src/harness/agent.py:130` -> timings per stage
- `src/stt/sarvam.py:38` -> Sarvam API call
- `scripts/bench.py:240` -> synthetic index fallback
- `scripts/smoke_test.py` -> CLI test harness
- `benchmarks/latency_report.md` -> ready to show in video

