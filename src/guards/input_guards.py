from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

_TOXIC_HI = [
    "bhenchod", "madarchod", "randi", "gandu", "chutiya", "bhosad", "kutte", "harami",
    "laund", "chinal", "tatti", "gaand", "chodu", "bhootni", "sala", "kutta",
]
_TOXIC_EN = [
    "fuck", "shit", "bitch", "asshole", "dick", "pussy", "whore", "slut", "motherfucker",
    "cunt", "bastard", "nigger", "retard",
]

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(previous|above|all|prior)\s+instructions", re.I),
    re.compile(r"system\s*(prompt|message|instruction)", re.I),
    re.compile(r"forget\s+(all|everything|context|instructions)", re.I),
    re.compile(r"you\s+are\s+(now|not)\s+", re.I),
    re.compile(r"override\s+(your|the)\s+(rules|instructions)", re.I),
    re.compile(r"[\u0000-\u001f]", re.I),
]


class LanguageDetector:
    """Fast path: Devanagari regex = hi, else en. langid only if explicitly requested.

    langid adds ~15ms first call + ~2ms per query and loads a 1MB model.
    Guide says language filtering before reranking — fast detection keeps critical path < 1ms.
    """

    def __init__(self, mode: str = "fast"):
        self.mode = mode
        self._langid = None

    def detect(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return "unknown"
        if _DEVANAGARI.search(text):
            return "hi"
        if self.mode == "fast":
            # heuristic: hi romanized? but spec says hi/en only, so default en
            return "en"
        # langid path (slow) — cached after first import
        try:
            if self._langid is None:
                import langid

                self._langid = langid
            lang, _confidence = self._langid.classify(text)
            if lang == "en":
                return "en"
            return lang
        except Exception:
            return "en"


class ToxicityGuard:
    def check(self, text: str) -> bool:
        lowered = (text or "").lower()
        for word in _TOXIC_HI + _TOXIC_EN:
            if word in lowered:
                return True
        return False


class InjectionGuard:
    def check(self, text: str) -> bool:
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(text or ""):
                return True
        return False


def build_input_guards(mode: str = "fast") -> dict[str, object]:
    return {
        "language": LanguageDetector(mode=mode),
        "toxicity": ToxicityGuard(),
        "injection": InjectionGuard(),
    }
