"""FastAPI web interface for Multi-Agent Movie Intelligence (Hugging Face Spaces / Docker)."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types
from pydantic import BaseModel, Field

from movie_intelligence.agent import root_agent

APP_NAME = "movie_intelligence"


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

app = FastAPI(title="Multi-Agent Movie Intelligence", docs_url=None, redoc_url=None)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    agent: str


CHAT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Criticus Cut — Multi-Agent Movie Intelligence</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0b1020; color: #e5e7eb; display: flex; flex-direction: column; height: 100vh; }
  header { padding: 14px 20px; background: #111827; border-bottom: 1px solid #1f2937; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 1.05rem; color: #f8fafc; }
  header span { font-size: 0.8rem; color: #94a3b8; }
  #chat { flex: 1; overflow-y: auto; padding: 20px; max-width: 820px; width: 100%; margin: 0 auto; box-sizing: border-box; display: flex; flex-direction: column; gap: 12px; }
  .msg { padding: 12px 15px; border-radius: 12px; line-height: 1.5; white-space: pre-wrap; max-width: 85%; unicode-bidi: plaintext; }
  .user { align-self: flex-end; background: #1d4ed8; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .meta { font-size: 0.72rem; color: #94a3b8; margin-bottom: 4px; }
  form { display: flex; gap: 10px; padding: 14px 20px; background: #111827; border-top: 1px solid #1f2937; max-width: 820px; width: 100%; margin: 0 auto; box-sizing: border-box; }
  input { flex: 1; padding: 11px 14px; border-radius: 10px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; font-size: 0.95rem; }
  button { padding: 11px 18px; border-radius: 10px; border: none; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: 0.5; cursor: wait; }
</style>
</head>
<body>
  <header>
    <h1>Criticus Cut — Multi-Agent Movie Intelligence</h1>
    <span>Google ADK · MCP · Guardrails</span>
  </header>
  <main id="chat">
    <div class="msg bot"><div class="meta">criticus_cut_director</div>Ask for movie recommendations, manage your watchlist, or request a spoiler-free review in English or Arabic.</div>
  </main>
  <form id="form">
    <input id="input" type="text" placeholder="Ask about a movie, watchlist, or review..." autocomplete="off" required />
    <button id="send" type="submit">Send</button>
  </form>
<script>
  let sessionId = null;
  const chat = document.getElementById("chat");
  const form = document.getElementById("form");
  const input = document.getElementById("input");
  const send = document.getElementById("send");

  function addMsg(role, text, meta) {
    const div = document.createElement("div");
    div.className = "msg " + role;
    if (meta) {
      const m = document.createElement("div");
      m.className = "meta";
      m.textContent = meta;
      div.appendChild(m);
    }
    div.appendChild(document.createTextNode(text));
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = input.value.trim();
    if (!message) return;
    addMsg("user", message);
    input.value = "";
    send.disabled = true;
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, session_id: sessionId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed");
      sessionId = data.session_id;
      addMsg("bot", data.reply, data.agent);
    } catch (err) {
      addMsg("bot", "Error: " + err.message, "system");
    } finally {
      send.disabled = false;
      input.focus();
    }
  });
</script>
</body>
</html>
"""


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "agent": root_agent.name}


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return CHAT_HTML


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise HTTPException(
            status_code=503,
            detail="LLM API key is not configured. Add OPENROUTER_API_KEY or GOOGLE_API_KEY in Space Secrets.",
        )

    session_id = req.session_id or uuid.uuid4().hex
    user_id = f"web_{session_id}"

    existing = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if existing is None:
        await session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )

    content = types.Content(
        role="user", parts=[types.Part.from_text(text=req.message.strip())]
    )
    reply_chunks: list[str] = []
    responding_agent = root_agent.name

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        if getattr(event, "author", None) and event.author != "user":
            responding_agent = event.author
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "text", None):
                    reply_chunks.append(part.text)

    reply_text = "\n".join(reply_chunks).strip() or "No response generated."
    return ChatResponse(
        session_id=session_id,
        reply=reply_text,
        agent=responding_agent,
    )
