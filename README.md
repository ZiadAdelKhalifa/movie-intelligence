---
title: Movie Intelligence
emoji: 🎬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
short_description: Multi-Agent AI Movie Intelligence (Google ADK & MCP)
---

# Multi-Agent Movie Intelligence System

[![CI](https://github.com/ZiadAdelKhalifa/movie-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/ZiadAdelKhalifa/movie-intelligence/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Google ADK](https://img.shields.io/badge/Google-ADK%20%7C%20MCP-4285F4.svg)](https://google.github.io/adk-docs/)

A multilingual, context-aware multi-agent AI system built with **Google Agent Development Kit (ADK)**, **Model Context Protocol (MCP)**, **LiteLLM / OpenRouter**, **Pydantic**, and layered deterministic **safety guardrails**.

## Architecture

```mermaid
flowchart TD
    U[User Query - Any Language] --> G1[before_model: 5-Regex Prompt Injection Guard]
    G1 --> R[Root Orchestrator: criticus_cut_director]
    R -->|Discovery & Tastes| A1[recommender_agent]
    R -->|Watchlist CRUD| A2[watchlist_manager_agent]
    R -->|Reviews & Analysis| A3[critic_agent]
    A1 --> M1[McpToolset: mcp-server-fetch]
    A3 --> M2[McpToolset: mcp-server-fetch]
    A2 --> G2[before_tool: Whitespace Strip & <=200-Char Title Check]
    G2 --> T[ToolContext Session-State Tools + Pydantic Models]
    A1 & A2 & A3 --> G3[after_model: PII Redactor - Emails & Phones]
    G3 --> O[Safe Multilingual Response]
```

## Key Features

- **Multi-Agent Orchestration**: `criticus_cut_director` (`root_agent`) dynamically routes requests across 3 specialist sub-agents (`recommender_agent`, `watchlist_manager_agent`, `critic_agent`) using agent descriptions.
- **Persistent Session State & Instruction Templating**: Uses `ToolContext.state` and ADK `{state_key?}` templates (`{preferred_language?}`, `{user_preferences?}`, `{watchlist?}`, `{last_recommended_movies?}`, `{last_movie_review?}`) so context survives across turns.
- **Model Context Protocol (MCP)**: Connects to `mcp-server-fetch` via a least-privilege filtered `McpToolset(tool_filter=["fetch"])` with pure-Python extraction (`--no-readability-js`) for fast live web retrieval.
- **Dual LLM Provider Support**: Switch seamlessly between **OpenRouter** (e.g., `openrouter/openai/gpt-4o-mini` via `LiteLlm`) and **Google Gemini Flash** (`gemini-3.5-flash-lite`) via a single `LLM_PROVIDER` env variable.
- **3-Layer Deterministic Guardrails (`guardrails.py`)**:
  1. `before_model_prompt_injection_guard`: 5 deterministic, zero-cost regex patterns blocking prompt-injection attempts.
  2. `before_tool_argument_validator`: Normalizes whitespace and enforces non-empty movie titles up to 200 characters.
  3. `after_model_pii_redactor`: Scans outgoing responses and redacts email addresses and phone numbers while preserving movie release years.
- **Pydantic Data Validation (`models.py`)**: Strict schemas (`WatchStatus`, `WatchlistItem`, `WatchlistResult`) for every watchlist operation.
- **Automated Testing (`tests/`)**: 15-test `pytest` suite verifying agent wiring, all 5 injection rules, tool argument validation, PII redaction, watchlist CRUD persistence, and OpenRouter/Gemini provider switching.

## Project Structure

```text
movie-intelligence/
├── movie_intelligence/
│   ├── __init__.py       # Exposes agent package for ADK CLI / adk web
│   ├── agent.py          # Criticus Cut Director (root_agent), 3 sub-agents & provider switcher
│   ├── guardrails.py     # 3 lifecycle safety callbacks (injection, arg validation, PII)
│   ├── models.py         # Pydantic schemas (WatchStatus, WatchlistItem, WatchlistResult)
│   └── tools.py          # ToolContext session-state watchlist tools & MCP Fetch toolset
├── tests/
│   └── test_guardrails_and_tools.py
├── .env.example          # Safe environment configuration template
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quickstart

### 1. Clone & Install

```powershell
git clone https://github.com/ZiadAdelKhalifa/movie-intelligence.git
cd movie-intelligence
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` and choose your provider:

```dotenv
# Choose "openrouter" or "gemini"
LLM_PROVIDER=openrouter

# Option 1: OpenRouter (fast OpenAI / multi-provider routing via LiteLLM)
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/openai/gpt-4o-mini
OPENROUTER_MAX_TOKENS=700

# Option 2: Google Gemini Flash (set LLM_PROVIDER=gemini above)
GOOGLE_GENAI_USE_VERTEXAI=FALSE
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Run Locally with ADK Web UI

```powershell
.\.venv\Scripts\adk.exe web
```

Open `http://127.0.0.1:8000`, select **`movie_intelligence`**, and enable **Token Streaming** in the top-right bar for instant word-by-word responses.

### 4. Run Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
