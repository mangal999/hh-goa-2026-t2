# Fix: sarvam_stt_error:403 invalid_api_key_error

Error:
```
Voice failed: sarvam_stt_error:403:{"error":{"message":"Invalid or missing authentication credentials","code":"invalid_api_key_error"}}
```

Means `SARVAM_API_KEY` is missing, truncated, or from wrong project. `src/stt/sarvam.py:35` sends `api-subscription-key: <key>` to `https://api.sarvam.ai/speech-to-text`.

## 1. Get a valid key (free, no card)

1. Go to https://www.sarvam.ai → Dashboard / Playground → Sign in (Google)
2. `API Keys` → `Create Key` → copy `sk_...` (starts with `sk_`, ~40 chars)
3. Check `Credits` > 0 (free starter credits auto-granted). 403 also if out of credits.

## 2. Local fix (.env)

```bash
# .env (in project root, same folder as app.py)
# NO quotes, NO spaces around =, single line:
SARVAM_API_KEY=sk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
GROQ_API_KEY=gsk_yyyyyyyyyyyyyyyyyyyy
# then restart:
PYTHONPATH=. .venv/bin/python app.py
# check in banner: STT: configured (app.py:15 _STT_OK)
```

Verify key is loaded:
```bash
PYTHONPATH=. .venv/bin/python -c "from src.config import get_settings; print(repr(get_settings().sarvam_api_key[:8]))"
# should print 'sk_xxxx' not '' 
```

Test key directly (without Gradio) — FIX for `body.file : Expected UploadFile, received: <class 'str'>`:

Your `body.file : Expected UploadFile` means curl sent file as string, not binary. Use `@` + `type=` and `file=` field name exactly:

```bash
# 1. create/check wav (16kHz mono, <20s, <5MB):
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 /tmp/q.wav && ls -lh /tmp/q.wav

# 2. correct curl (note: file=@...;type=audio/wav and model/language_code fields):
curl -X POST https://api.sarvam.ai/speech-to-text \
  -H "api-subscription-key: $SARVAM_API_KEY" \
  -F "file=@/tmp/q.wav;type=audio/wav" \
  -F "model=saaras:v3" \
  -F "language_code=hi-IN"

# WRONG -> 400 invalid_request: -F "file=/tmp/q.wav"            (missing @)
# WRONG -> 400 invalid_request: --data-raw '{"file":"..."}'     (JSON instead of multipart)
# WRONG -> 400 invalid_request: -F "file=@/tmp/q.wav;type=audio/wav" -H "Content-Type: application/json"

# 200 + {"transcript":"..."} = key ok
# 403 = key bad
# 400 body.file... = fix the -F line above
```

Or python (uses `src/stt/sarvam.py:38` multipart correctly):
```bash
PYTHONPATH=. .venv/bin/python -c "
from src.config import get_settings; from src.stt.sarvam import SarvamSTT
s=SarvamSTT(get_settings().sarvam_api_key)
print(s.transcribe('/tmp/q.wav', language_code='hi-IN'))
"
# need absolute path, file must exist
```

## 3. HF Space fix

Space → Settings → Variables and secrets → Add secret:
- `SARVAM_API_KEY` = `sk_...`
- `GROQ_API_KEY` = `gsk_...`
- `INDEX_REPO` = `yourname/msmarco-xi-index`
Restart Space (Factory reboot). Banner should show `STT: configured`.

## 4. For demo video without fixing key

Text tab (`app.py:69`) does **not** need Sarvam — it bypasses STT and goes straight to `agent.ask_text` (hybrid retrieval → answer). Record video with Text queries:
- `What was the immediate impact of the Manhattan project?`
- `प्रकाश संश्लेषण क्या है?`
Then add one `Upload` voice clip after key is fixed to prove `audio → transcript → answer` chain.

## 5. Common pitfalls
- Copied with trailing newline/space → trim
- Using `GROQ_API_KEY` in `SARVAM_API_KEY` field
- `ENV_FILE` override: if you set `ENV_FILE` env var, `.env` is ignored (`src/config.py:15`)
- Cached settings: after editing `.env`, restart python (`get_settings.cache_clear()` is called in bench but not in app)
