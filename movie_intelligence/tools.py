"""Custom ADK tools (using ToolContext session state) and MCP Fetch toolset."""

from __future__ import annotations

import sys
from typing import Any, Optional

from google.adk.tools import ToolContext
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

from .models import WatchStatus, WatchlistItem, WatchlistResult

WATCHLIST_STATE_KEY = "watchlist"
PREFERENCES_STATE_KEY = "user_preferences"
LANGUAGE_STATE_KEY = "preferred_language"


def create_fetch_mcp_toolset() -> McpToolset:
    """Create a least-privilege McpToolset connected to mcp-server-fetch via stdio.

    Uses sys.executable so it works reliably inside the active virtual environment
    on Windows, macOS, and Linux without requiring external uv/npx binaries.
    """
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=["-m", "mcp_server_fetch", "--no-readability-js"],
            ),
            timeout=15.0,
        ),
        tool_filter=["fetch"],
    )


def _load_watchlist(tool_context: ToolContext) -> list[WatchlistItem]:
    """Load and validate watchlist items from ADK session state."""
    raw_items = tool_context.state.get(WATCHLIST_STATE_KEY, [])
    items: list[WatchlistItem] = []
    for raw in raw_items:
        if isinstance(raw, WatchlistItem):
            items.append(raw)
        elif isinstance(raw, dict):
            items.append(WatchlistItem.model_validate(raw))
    return items


def _save_watchlist(
    tool_context: ToolContext, items: list[WatchlistItem]
) -> None:
    """Persist serialized watchlist items back into ADK session state."""
    tool_context.state[WATCHLIST_STATE_KEY] = [
        item.model_dump(mode="json") for item in items
    ]


def add_to_watchlist(
    title: str,
    tool_context: ToolContext,
    year: Optional[int] = None,
    genre: Optional[str] = None,
    status: str = "plan_to_watch",
    rating: Optional[float] = None,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """Add a movie to the user's persistent session watchlist.

    Args:
        title: Movie title (1-200 characters).
        tool_context: ADK runtime context for session state persistence.
        year: Optional release year (e.g., 2010).
        genre: Optional genre or comma-separated genres (e.g., 'Sci-Fi, Thriller').
        status: One of 'plan_to_watch', 'watching', or 'watched'.
        rating: Optional personal rating between 0.0 and 10.0.
        notes: Optional personal notes about the movie.

    Returns:
        Structured WatchlistResult dictionary.
    """
    items = _load_watchlist(tool_context)

    for existing in items:
        if existing.title.casefold() == title.casefold():
            result = WatchlistResult(
                status="error",
                action="add",
                message=f"'{existing.title}' is already in your watchlist.",
                item=existing,
                watchlist=items,
                total_count=len(items),
            )
            return result.model_dump(mode="json")

    try:
        watch_status = WatchStatus(status)
        new_item = WatchlistItem(
            title=title,
            year=year,
            genre=genre,
            status=watch_status,
            rating=rating,
            notes=notes,
        )
    except Exception as exc:
        result = WatchlistResult(
            status="error",
            action="add",
            message=f"Invalid movie data: {exc}",
            watchlist=items,
            total_count=len(items),
        )
        return result.model_dump(mode="json")

    items.append(new_item)
    _save_watchlist(tool_context, items)

    result = WatchlistResult(
        status="success",
        action="add",
        message=f"Added '{new_item.title}' to your watchlist.",
        item=new_item,
        watchlist=items,
        total_count=len(items),
    )
    return result.model_dump(mode="json")


def remove_from_watchlist(
    title: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Remove a movie from the user's session watchlist by title (case-insensitive).

    Args:
        title: Movie title to remove.
        tool_context: ADK runtime context for session state persistence.

    Returns:
        Structured WatchlistResult dictionary.
    """
    items = _load_watchlist(tool_context)
    removed_item: Optional[WatchlistItem] = None
    remaining: list[WatchlistItem] = []

    for item in items:
        if removed_item is None and item.title.casefold() == title.casefold():
            removed_item = item
        else:
            remaining.append(item)

    if removed_item is None:
        result = WatchlistResult(
            status="error",
            action="remove",
            message=f"'{title}' was not found in your watchlist.",
            watchlist=items,
            total_count=len(items),
        )
        return result.model_dump(mode="json")

    _save_watchlist(tool_context, remaining)
    result = WatchlistResult(
        status="success",
        action="remove",
        message=f"Removed '{removed_item.title}' from your watchlist.",
        item=removed_item,
        watchlist=remaining,
        total_count=len(remaining),
    )
    return result.model_dump(mode="json")


def get_watchlist(
    tool_context: ToolContext,
    status_filter: Optional[str] = None,
) -> dict[str, Any]:
    """Retrieve all movies currently stored in the user's session watchlist.

    Args:
        tool_context: ADK runtime context for session state persistence.
        status_filter: Optional status filter ('plan_to_watch', 'watching', 'watched').

    Returns:
        Structured WatchlistResult dictionary.
    """
    items = _load_watchlist(tool_context)

    if status_filter:
        try:
            target_status = WatchStatus(status_filter)
        except ValueError:
            result = WatchlistResult(
                status="error",
                action="list",
                message=(
                    f"Invalid status filter '{status_filter}'. "
                    "Use 'plan_to_watch', 'watching', or 'watched'."
                ),
                watchlist=items,
                total_count=len(items),
            )
            return result.model_dump(mode="json")
        filtered = [item for item in items if item.status == target_status]
    else:
        filtered = items

    result = WatchlistResult(
        status="success",
        action="list",
        message=f"Found {len(filtered)} movie(s) in your watchlist.",
        watchlist=filtered,
        total_count=len(filtered),
    )
    return result.model_dump(mode="json")


def update_watchlist_item(
    title: str,
    tool_context: ToolContext,
    status: Optional[str] = None,
    rating: Optional[float] = None,
    notes: Optional[str] = None,
) -> dict[str, Any]:
    """Update the watch status, personal rating, or notes for an existing watchlist movie.

    Args:
        title: Movie title to update.
        tool_context: ADK runtime context for session state persistence.
        status: New status ('plan_to_watch', 'watching', or 'watched').
        rating: Updated personal rating between 0.0 and 10.0.
        notes: Updated personal notes.

    Returns:
        Structured WatchlistResult dictionary.
    """
    items = _load_watchlist(tool_context)

    for idx, item in enumerate(items):
        if item.title.casefold() == title.casefold():
            update_data = item.model_dump()
            if status is not None:
                update_data["status"] = status
            if rating is not None:
                update_data["rating"] = rating
            if notes is not None:
                update_data["notes"] = notes

            try:
                updated_item = WatchlistItem.model_validate(update_data)
            except Exception as exc:
                result = WatchlistResult(
                    status="error",
                    action="update",
                    message=f"Invalid update values: {exc}",
                    item=item,
                    watchlist=items,
                    total_count=len(items),
                )
                return result.model_dump(mode="json")

            items[idx] = updated_item
            _save_watchlist(tool_context, items)
            result = WatchlistResult(
                status="success",
                action="update",
                message=f"Updated '{updated_item.title}' in your watchlist.",
                item=updated_item,
                watchlist=items,
                total_count=len(items),
            )
            return result.model_dump(mode="json")

    result = WatchlistResult(
        status="error",
        action="update",
        message=f"'{title}' was not found in your watchlist.",
        watchlist=items,
        total_count=len(items),
    )
    return result.model_dump(mode="json")


def save_user_preferences(
    tool_context: ToolContext,
    favorite_genres: Optional[str] = None,
    preferred_language: Optional[str] = None,
    mood_or_notes: Optional[str] = None,
) -> dict[str, Any]:
    """Save the user's movie tastes and language preferences into session state.

    These keys feed directly into ADK instruction templating across all agents
    so context survives across turns.

    Args:
        tool_context: ADK runtime context for session state persistence.
        favorite_genres: Preferred movie genres (e.g., 'Sci-Fi, Mystery, Drama').
        preferred_language: User's preferred conversation/movie language (e.g., 'Arabic', 'English').
        mood_or_notes: Extra taste preferences (e.g., 'mind-bending endings, no horror').

    Returns:
        Structured dictionary confirming saved preferences.
    """
    prefs: dict[str, Any] = dict(tool_context.state.get(PREFERENCES_STATE_KEY, {}))
    if favorite_genres:
        prefs["favorite_genres"] = favorite_genres
    if mood_or_notes:
        prefs["mood_or_notes"] = mood_or_notes
    if preferred_language:
        tool_context.state[LANGUAGE_STATE_KEY] = preferred_language
        prefs["preferred_language"] = preferred_language

    tool_context.state[PREFERENCES_STATE_KEY] = prefs
    return {
        "status": "success",
        "action": "preferences",
        "message": "Saved your movie preferences for this session.",
        "user_preferences": prefs,
    }
