# SELECTABLE COMMANDS — copy by selecting line in opencode

# === Setup ===
cp .env.example .env

# === Synthetic index (no download, instant) ===
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 10 --warmup 2
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 100 --warmup 10
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 1 --warmup 0 --out /tmp/x.json

# === Real index local ===
PYTHONPATH=. .venv/bin/python scripts/download_data.py --language hi --split train --limit 500
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size smoke --languages hi,en
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --size dev --languages hi,en
PYTHONPATH=. .venv/bin/python scripts/build_index.py --parquet data/raw/hi_train.parquet --limit 10000 --languages hi,en --strategies fixed,recursive,doc

# === Run app ===
PYTHONPATH=. .venv/bin/python app.py
GRADIO_SHARE=1 PYTHONPATH=. .venv/bin/python app.py
PYTHONPATH=. .venv/bin/python app.py --share
uvicorn app.api:app --port 8000 --reload

# === Health + API ===
curl http://localhost:8000/health
curl http://localhost:7860/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"query":"What was the immediate impact of the Manhattan project?","language":"en"}'
curl -X POST http://localhost:8000/ask_voice -H "Content-Type: application/json" -d '{"audio_path":"/tmp/q.wav","language":"hi"}'

# === Voice tests ===
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py --audio /path/to/query_hi.wav --language hi
PYTHONPATH=. .venv/bin/python scripts/smoke_test.py --query "प्रकाश संश्लेषण क्या है?" --language hi
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 query_hi.wav
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 q.wav

# === Direct python tests ===
PYTHONPATH=. .venv/bin/python -c "from src.config import get_settings; print(repr(get_settings().sarvam_api_key[:8]))"
PYTHONPATH=. .venv/bin/python -c "from src.config import Settings; from src.rag import build_agent; agent=build_agent(Settings(rag_mode='extractive')); print(agent.ask_text('What is photosynthesis?', 'en').model_dump_json(indent=2))"

# === Sarvam key test (FIX body.file Expected UploadFile) ===
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 /tmp/q.wav && ls -lh /tmp/q.wav
curl -X POST https://api.sarvam.ai/speech-to-text -H "api-subscription-key: $SARVAM_API_KEY" -F "file=@/tmp/q.wav;type=audio/wav" -F "model=saaras:v3" -F "language_code=hi-IN"
PYTHONPATH=. .venv/bin/python -c "from src.config import get_settings; from src.stt.sarvam import SarvamSTT; s=SarvamSTT(get_settings().sarvam_api_key); print(s.transcribe('/tmp/q.wav', language_code='hi-IN'))"

# === Bench + reports ===
PYTHONPATH=. .venv/bin/python scripts/bench.py --synthetic --n 100 --warmup 10 --out benchmarks/latency_report.json --markdown benchmarks/latency_report.md
cat benchmarks/latency_report.json
cat benchmarks/latency_report.md
ls -lh data/index/
ls -lh data/index/hi/ data/index/en/

# === Browser console checks (paste in Chrome F12) ===
window.isSecureContext
navigator.mediaDevices
navigator.mediaDevices.getUserMedia({audio:true}).then(s=>{console.log("mic ok", s.getTracks()); s.getTracks().forEach(t=>t.stop())}).catch(e=>console.error("mic fail", e))

# === Chrome flag for LAN IP ===
chrome://flags/#unsafely-treat-insecure-origin-as-secure

# === Voice tab note ===
# Go to Voice tab -> microphone or upload a WAV (16kHz mono, 3-5s) -> Ask (voice)

# === Check index fix ===
curl http://localhost:7860/health
ls -lh data/index/

