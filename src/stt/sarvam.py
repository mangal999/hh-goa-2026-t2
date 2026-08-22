from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx

from src.models.schemas import Transcript


class SarvamSTTError(RuntimeError):
    pass


class SarvamSTT:
    BASE_URL = "https://api.sarvam.ai"

    def __init__(self, api_key: str, model: str = "saaras:v3", timeout_s: float = 20.0):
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
            raise SarvamSTTError("SARVAM_API_KEY is not set")
        path = Path(audio_path)
        if not path.exists():
            raise SarvamSTTError(f"audio file not found: {path}")

        headers = {"api-subscription-key": self.api_key}
        with path.open("rb") as f:
            data = {"model": self.model, "language_code": language_code, "mode": mode}
            files = {"file": (path.name, f, "audio/wav")}
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(f"{self.BASE_URL}/speech-to-text", headers=headers, data=data, files=files)

        if resp.status_code >= 400:
            raise SarvamSTTError(f"sarvam_stt_error:{resp.status_code}:{resp.text[:300]}")

        payload = resp.json()
        transcript = payload.get("transcript", "").strip()
        raw_lang = payload.get("language_code") or language_code
        # normalize hi-IN -> hi for our index (hi,en only)
        language = raw_lang.split("-")[0].split("_")[0].lower() if raw_lang else "hi"
        return Transcript(text=transcript, language=language, source="sarvam")
