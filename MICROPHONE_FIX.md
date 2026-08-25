# Fix: `getUserMedia` / microphone error in Gradio Voice tab

Error:
```
record.esm-Res0U6Io.js:1 Uncaught (in promise) Error: Error accessing the microphone: Cannot read properties of undefined (reading 'getUserMedia')
```

**Root cause:** `navigator.mediaDevices.getUserMedia` only works in a **secure context** (HTTPS or `http://localhost`). `app.py:64` uses `gr.Audio(sources=["microphone","upload"])` — mic fails if you open `http://192.168.x.x:7860` or `http://<server-ip>:7860` over plain HTTP. Chrome treats it as insecure and `mediaDevices` is `undefined`.

`http://localhost:7860` and any `https://` URL **do** work (localhost is whitelisted as secure).

## Fix — pick one:

### 1. Use localhost (same machine)
```bash
PYTHONPATH=. .venv/bin/python app.py
# open EXACTLY http://localhost:7860  — NOT http://127.0.0.1:7860 or http://192.168.x.x:7860
# test in Chrome console: navigator.mediaDevices.getUserMedia({audio:true}).then(()=>console.log("ok"))
```

### 2. Use Gradio Share (HTTPS, works from any device — best for demo video)
```bash
PYTHONPATH=. .venv/bin/python app.py --share
# or
GRADIO_SHARE=1 PYTHONPATH=. .venv/bin/python app.py
# -> prints https://xxxx.gradio.live  — open that, mic works everywhere, no flags needed
# app.py:85 handles this
```

### 3. Upload instead of mic (always works, no permission needed)
In `Voice` tab (`app.py:64`) click upload icon → choose a pre-recorded WAV (16kHz mono, 3-5s):
```bash
ffmpeg -f pulse -t 5 -ar 16000 -ac 1 query_hi.wav
# or phone recorder -> .wav/.mp3 -> upload
```
Even with mic blocked, upload bypasses `getUserMedia`.

### 4. Allow insecure origin via Chrome flag (LAN IP testing)
If you must use `http://192.168.1.5:7860`:
1. Open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
2. Add `http://192.168.1.5:7860` (your exact IP:port) → Enable → Relaunch
3. Site settings → `chrome://settings/content/microphone` → Allow `http://192.168.1.5:7860`

### 5. Check browser permissions
- Lock icon left of URL → Site settings → Microphone → Allow
- System settings: Ubuntu `Settings → Privacy → Microphone` → allow Chrome
- No other app holding mic (Zoom/Teams)
- Try fresh tab + reload after allowing

## On HuggingFace Space
No fix needed — Spaces are `https://*.hf.space` (secure), mic works out of the box. Set `SARVAM_API_KEY` in Space → Settings → Variables and secrets, else `app.py:44` returns `Voice is disabled`.

## Quick test

```bash
# Chrome console (F12) on your Gradio page:
navigator.mediaDevices.getUserMedia({audio:true}).then(s=>{console.log("mic ok", s.getTracks()); s.getTracks().forEach(t=>t.stop())}).catch(e=>console.error("mic fail", e))

# If that logs "mic ok" but Gradio still fails: hard-reload (Ctrl+Shift+R) and allow permission prompt.
```

## For video recording
Use **Option 2 (--share)** for the cleanest demo — gives you an HTTPS link you can screen-record without ever touching `chrome://flags`, and judges can open the same link later.
