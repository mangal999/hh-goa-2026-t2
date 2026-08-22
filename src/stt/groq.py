from __future__ import annotations

from pathlib import Path

import httpx

from src.models.schemas import Transcript


class GroqSTTError(RuntimeError):
    pass


class GroqSTT:
    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self, api_key: str, model: str = "whisper-large-v3", timeout_s: float = 30.0):
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def transcribe(
        self,
        audio_path: str | Path,
        language_code: str = "hi-IN",
        mode: str = "transcribe",
    ) -> Transcript:
        if not self.api_key:
            raise GroqSTTError("GROQ_API_KEY is not set")
        path = Path(audio_path)
        if not path.exists():
            raise GroqSTTError(f"audio file not found: {path}")
        # Groq whisper language: map hi-IN -> hi, en-IN -> en
        lang = language_code.split("-")[0] if "-" in language_code else language_code
        # whisper prompt supports hi, en, etc.
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with path.open("rb") as f:
            files = {"file": (path.name, f, "audio/wav")}
            data = {"model": self.model, "language": lang, "response_format": "json"}
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(f"{self.BASE_URL}/audio/transcriptions", headers=headers, data=data, files=files)
        if resp.status_code >= 400:
            raise GroqSTTError(f"groq_stt_error:{resp.status_code}:{resp.text[:300]}")
        payload = resp.json()
        transcript = (payload.get("text") or "").strip()
        return Transcript(text=transcript, language=lang, source="groq-whisper")
