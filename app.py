"""Gradio web interface for Multi-Agent Movie Intelligence (Hugging Face Spaces)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

try:
    import spaces
except ImportError:  # Local / CI environments without Hugging Face ZeroGPU runtime
    spaces = None

from movie_intelligence.agent import root_agent

APP_NAME = "movie_intelligence"


def _gpu_decorator():
    return spaces.GPU if spaces is not None else (lambda fn: fn)


@_gpu_decorator()
def _zerogpu_ready() -> str:
    """Register a @spaces.GPU hook so Hugging Face ZeroGPU runtime keeps the Space alive."""
    return "ready"


def _default_session_db_url() -> str:
    db_path = Path(tempfile.gettempdir()) / "movie_intelligence_sessions.db"
    return f"sqlite+aiosqlite:///{db_path.as_posix()}"


session_service = DatabaseSessionService(
    db_url=os.getenv("SESSION_DB_URL", _default_session_db_url())
)
runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service,
)


async def chat_turn(message: str, session_id: str = "default") -> str:
    """Run one turn through the multi-agent ADK Runner with persistent session state."""
    clean_msg = (message or "").strip()
    if not clean_msg:
        return "Please enter a message."

    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return (
            "LLM API key is not configured yet. "
            "Add OPENROUTER_API_KEY or GOOGLE_API_KEY in Hugging Face Space Secrets."
        )

    user_id = f"hf_{session_id}"
    existing = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if existing is None:
        await session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )

    content = types.Content(role="user", parts=[types.Part.from_text(text=clean_msg)])
    reply_chunks: list[str] = []

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    reply_chunks.append(part.text)

    return "\n".join(reply_chunks).strip() or "No response generated."


async def respond(message: str, history: list, request: gr.Request) -> str:
    session_id = getattr(request, "session_hash", None) or "default"
    return await chat_turn(message, session_id=session_id)


demo = gr.ChatInterface(
    fn=respond,
    title="Criticus Cut — Multi-Agent Movie Intelligence",
    description=(
        "Multilingual AI Movie Assistant powered by **Google ADK**, **MCP Fetch**, "
        "and **3-Layer Deterministic Guardrails** (Recommender · Watchlist Manager · Critic)."
    ),
    examples=[
        "Recommend 3 mind-bending sci-fi movies like Inception",
        "رشحلي 3 أفلام غموض وتشويق بدون حرق",
        "Add Interstellar (2014) to my watchlist",
        "Give me a spoiler-free review of Oppenheimer",
    ],
)


if __name__ == "__main__":
    demo.launch()
