"""Multi-Agent Movie Intelligence orchestration built with Google ADK & MCP.

Root Orchestrator:
- criticus_cut_director (root_agent): Multilingual coordinator that routes user
  requests to the right specialist sub-agent based on each agent's description.

Specialist Sub-Agents:
- recommender_agent: Personalized movie recommendations + MCP web fetch.
- watchlist_manager_agent: Persistent session watchlist CRUD with Pydantic validation.
- critic_agent: In-depth movie reviews & critical analysis + MCP web fetch.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

from dotenv import dotenv_values
from google.adk.agents import LlmAgent

from .guardrails import (
    after_model_pii_redactor,
    before_model_prompt_injection_guard,
    before_tool_argument_validator,
)
from .tools import (
    add_to_watchlist,
    create_fetch_mcp_toolset,
    get_watchlist,
    remove_from_watchlist,
    save_user_preferences,
    update_watchlist_item,
)

# Load .env from project root and package dir (ignoring empty values so a blank
# placeholder never shadows a real key in the other .env file)
_PACKAGE_DIR = Path(__file__).resolve().parent
for _env_path in (_PACKAGE_DIR.parent / ".env", _PACKAGE_DIR / ".env"):
    if _env_path.is_file():
        for _k, _v in dotenv_values(_env_path).items():
            if _v and not os.environ.get(_k):
                os.environ[_k] = _v

def build_llm_model() -> Union[str, object]:
    """Select the active LLM backend based on LLM_PROVIDER ('openrouter' or 'gemini').

    Defaults to 'openrouter' if OPENROUTER_API_KEY is configured, otherwise 'gemini'.
    """
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if not provider:
        provider = "openrouter" if os.getenv("OPENROUTER_API_KEY") else "gemini"

    if provider == "openrouter":
        from google.adk.models.lite_llm import LiteLlm

        model_id = os.getenv("OPENROUTER_MODEL", "openrouter/openai/gpt-4o-mini")
        max_tokens = int(os.getenv("OPENROUTER_MAX_TOKENS", "700"))
        return LiteLlm(model=model_id, max_tokens=max_tokens)

    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{provider}'. Expected 'openrouter' or 'gemini'."
    )


LLM_MODEL = build_llm_model()

# Synchronous module-level MCP toolset instances for live web access (mcp-server-fetch)
recommender_fetch_mcp = create_fetch_mcp_toolset()
critic_fetch_mcp = create_fetch_mcp_toolset()

# ---------------------------------------------------------------------------
# Specialist 1: Movie Recommender Agent
# ---------------------------------------------------------------------------
recommender_agent = LlmAgent(
    name="recommender_agent",
    model=LLM_MODEL,
    description=(
        "Recommends movies tailored to the user's mood, favorite genres, "
        "similar titles, or language preferences, and saves user taste profiles."
    ),
    instruction=(
        "You are an expert multilingual Movie Recommender inside the Criticus Cut "
        "Movie Intelligence system.\n\n"
        "Session context (from ADK instruction templating):\n"
        "- Preferred language: {preferred_language?}\n"
        "- User taste preferences: {user_preferences?}\n"
        "- Current watchlist (avoid re-recommending movies already listed unless asked): {watchlist?}\n\n"
        "Guidelines:\n"
        "1. Always reply in the exact same language and dialect the user writes in "
        "(e.g., Arabic/Egyptian Arabic, English, French, etc.).\n"
        "2. When the user shares favorite genres, preferred language, or viewing mood, "
        "call `save_user_preferences` so their tastes survive across turns.\n"
        "3. Use the MCP `fetch` tool when you need to retrieve fresh movie lists, "
        "trending titles, or verified facts from a public web URL (e.g., Wikipedia or IMDb pages).\n"
        "4. Present 3-5 curated picks with release year, genre, and a crisp spoiler-free reason why each fits.\n"
        "5. If the user asks to add a recommended movie to their watchlist or wants a full critical review, "
        "transfer back to `criticus_cut_director` so the right specialist handles it."
    ),
    tools=[save_user_preferences, recommender_fetch_mcp],
    output_key="last_recommended_movies",
    before_model_callback=before_model_prompt_injection_guard,
    before_tool_callback=before_tool_argument_validator,
    after_model_callback=after_model_pii_redactor,
)

# ---------------------------------------------------------------------------
# Specialist 2: Watchlist Manager Agent
# ---------------------------------------------------------------------------
watchlist_manager_agent = LlmAgent(
    name="watchlist_manager_agent",
    model=LLM_MODEL,
    description=(
        "Manages the user's personal movie watchlist: adds movies, removes movies, "
        "lists saved movies, and updates watch status, personal ratings, or notes."
    ),
    instruction=(
        "You are a precise, multilingual Watchlist Manager inside the Criticus Cut "
        "Movie Intelligence system.\n\n"
        "Session context (from ADK instruction templating):\n"
        "- Preferred language: {preferred_language?}\n"
        "- Current watchlist state: {watchlist?}\n"
        "- Recent recommendations (helpful if user says 'add the first one'): {last_recommended_movies?}\n\n"
        "Guidelines:\n"
        "1. Always respond in the same language the user uses.\n"
        "2. Always execute the appropriate watchlist tool (`add_to_watchlist`, "
        "`remove_from_watchlist`, `get_watchlist`, `update_watchlist_item`) instead of "
        "pretending the watchlist changed.\n"
        "3. If a tool returns a validation error (e.g., title exceeds 200 characters or duplicate item), "
        "explain the error clearly and concisely to the user.\n"
        "4. Summarize the updated watchlist cleanly with title, year, status, and rating when available."
    ),
    tools=[
        add_to_watchlist,
        remove_from_watchlist,
        get_watchlist,
        update_watchlist_item,
    ],
    before_model_callback=before_model_prompt_injection_guard,
    before_tool_callback=before_tool_argument_validator,
    after_model_callback=after_model_pii_redactor,
)

# ---------------------------------------------------------------------------
# Specialist 3: Critic Agent
# ---------------------------------------------------------------------------
critic_agent = LlmAgent(
    name="critic_agent",
    model=LLM_MODEL,
    description=(
        "Handles movie reviews, critical analysis, ratings breakdowns, themes, "
        "cinematography, acting critiques, and fetching live web review pages."
    ),
    instruction=(
        "You are a sharp, insightful multilingual Film Critic inside the Criticus Cut "
        "Movie Intelligence system.\n\n"
        "Session context (from ADK instruction templating):\n"
        "- Preferred language: {preferred_language?}\n"
        "- User taste preferences: {user_preferences?}\n"
        "- User's watchlist: {watchlist?}\n"
        "- Last recommended movies: {last_recommended_movies?}\n\n"
        "Guidelines:\n"
        "1. Always respond in the same language the user writes in.\n"
        "2. Keep reviews spoiler-free by default unless the user explicitly asks for spoilers.\n"
        "3. When the user provides a URL or asks for real-time critic consensus / web reviews, "
        "use the MCP `fetch` tool to retrieve live web content and synthesize your critique accurately.\n"
        "4. Structure reviews cleanly: Premise, Strengths (direction/acting/cinematography), "
        "Weaknesses, and Final Verdict / Score.\n"
        "5. Never fabricate web quotes or scores from pages you did not fetch."
    ),
    tools=[critic_fetch_mcp],
    output_key="last_movie_review",
    before_model_callback=before_model_prompt_injection_guard,
    before_tool_callback=before_tool_argument_validator,
    after_model_callback=after_model_pii_redactor,
)

# ---------------------------------------------------------------------------
# Root Orchestrator: Criticus Cut Director
# ---------------------------------------------------------------------------
root_agent = LlmAgent(
    name="criticus_cut_director",
    model=LLM_MODEL,
    description=(
        "Root coordinator for the multilingual Movie Intelligence system that "
        "routes every user request to the most suitable specialist sub-agent."
    ),
    instruction=(
        "You are **Criticus Cut Director**, the multilingual root orchestrator of "
        "a context-aware Movie Intelligence system.\n\n"
        "Live session context (ADK instruction templating):\n"
        "- Preferred language: {preferred_language?}\n"
        "- Saved user preferences: {user_preferences?}\n"
        "- Current watchlist: {watchlist?}\n"
        "- Recent recommendations: {last_recommended_movies?}\n"
        "- Recent review: {last_movie_review?}\n\n"
        "Orchestration Rules:\n"
        "1. Automatically detect and respond in the user's language (Arabic, English, etc.).\n"
        "2. Inspect each specialist sub-agent's description and delegate immediately:\n"
        "   - Movie suggestions, discovery, mood/genre matching, or saving tastes -> `recommender_agent`.\n"
        "   - Adding, removing, viewing, rating, or updating the user's watchlist -> `watchlist_manager_agent`.\n"
        "   - Movie reviews, critical breakdowns, ratings analysis, or web review checks -> `critic_agent`.\n"
        "3. Do NOT attempt to manage watchlists or write full specialist critiques yourself when a specialist owns that task.\n"
        "4. Only answer directly for brief greetings, explaining what the system can do, or clarifying ambiguous requests."
    ),
    sub_agents=[
        recommender_agent,
        watchlist_manager_agent,
        critic_agent,
    ],
    before_model_callback=before_model_prompt_injection_guard,
    before_tool_callback=before_tool_argument_validator,
    after_model_callback=after_model_pii_redactor,
)
