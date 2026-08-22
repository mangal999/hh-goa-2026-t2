from __future__ import annotations

import json
import os

import gradio as gr

from src.config import get_settings
from src.rag import build_agent

settings = get_settings()
agent = build_agent(settings)

_LLM_OK = bool(settings.provider_chain)
_STT_OK = bool(settings.sarvam_api_key)


def format_response(resp) -> str:
    lines = []
    if resp.refusal:
        lines.append("## \u274c Refusal")
        lines.append(f"**Reason:** `{resp.refusal_reason}`")
    else:
        lines.append("## \u2705 Answer")
        lines.append(resp.answer)
        lines.append(f"\n**Grounded:** `{resp.grounded}`  **Confidence:** `{resp.confidence:.2f}`")
    lines.append("\n## \u23f1 Latency (ms)")
    lines.append(json.dumps(resp.timings, indent=2))
    if resp.sources:
        lines.append("\n## \U0001f4e4 Sources")
        for s in resp.sources[:3]:
            lines.append(f"- `{s.score:.3f}` {s.text[:120]}")
    return "\n".join(lines)


def ask_text(query: str, language: str) -> str:
    if not query.strip():
        return "Type a question first."
    resp = agent.ask_text(query, language or None)
    return format_response(resp)


def ask_voice(audio_path: str, language: str) -> str:
    if not _STT_OK:
        return "Voice is disabled: add the `SARVAM_API_KEY` secret to this Space."
    if not audio_path:
        return "Record a question first."
    try:
        resp = agent.ask_voice(audio_path, language or None)
        return format_response(resp)
    except Exception as e:
        return f"Voice failed: {e}"


with gr.Blocks(title="Voice-Enabled RAG - HH Goa 2026 Task 2") as demo:
    gr.Markdown("# Voice-Enabled RAG (MSMARCO-XI)")
    gr.Markdown(
        "Voice input → Sarvam STT → hybrid retrieval (FAISS + BM25 + RRF) → grounded answer. "
        f"Index: {agent.index.total_chunks} chunks in {agent.index.languages()}. "
        f"LLM: {'configured' if _LLM_OK else 'MISSING GROQ_API_KEY'}. "
        f"STT: {'configured' if _STT_OK else 'MISSING SARVAM_API_KEY'}."
    )
    with gr.Tab("Voice"):
        audio = gr.Audio(type="filepath", sources=["microphone", "upload"], label="Speak your question")
        voice_lang = gr.Textbox(value="", placeholder="auto-detect (hi/en)", label="Language override")
        voice_btn = gr.Button("Ask (voice)")
        voice_out = gr.Markdown()
        voice_btn.click(ask_voice, inputs=[audio, voice_lang], outputs=voice_out)
    with gr.Tab("Text"):
        query = gr.Textbox(
            value="What was the immediate impact of the success of the Manhattan project?",
            label="Question",
        )
        text_lang = gr.Textbox(value="", placeholder="auto-detect (hi/en)", label="Language override")
        text_btn = gr.Button("Ask (text)")
        text_out = gr.Markdown()
        text_btn.click(ask_text, inputs=[query, text_lang], outputs=text_out)


if __name__ == "__main__":
    # No-host demo: set GRADIO_SHARE=1 to get a public *.gradio.live URL via ngrok
    # or run: python app.py --share
    import sys

    share = os.getenv("GRADIO_SHARE") == "1" or "--share" in sys.argv
    demo.launch(share=share, server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
