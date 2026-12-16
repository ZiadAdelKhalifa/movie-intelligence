"""Pydantic data models for the Multi-Agent Movie Intelligence system."""

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WatchStatus(str, Enum):
    """Allowed tracking states for a movie in the user's watchlist."""

    PLAN_TO_WATCH = "plan_to_watch"
    WATCHING = "watching"
    WATCHED = "watched"


class WatchlistItem(BaseModel):
    """Validated representation of a single movie in the user's watchlist."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Movie title (1 to 200 characters).",
    )
    year: Optional[int] = Field(
        default=None,
        ge=1888,
        le=2100,
        description="Release year of the movie.",
    )
    genre: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Primary genre or comma-separated genres.",
    )
    status: WatchStatus = Field(
        default=WatchStatus.PLAN_TO_WATCH,
        description="Current watch status.",
    )
    rating: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="User personal rating from 0.0 to 10.0.",
    )
    notes: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional personal notes or who recommended it.",
    )
    added_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp when the item was added.",
    )

    @field_validator("title")
    @classmethod
    def validate_title_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Movie title must not be empty or whitespace.")
        return cleaned


class WatchlistResult(BaseModel):
    """Structured tool response returned by all Watchlist Manager tools."""

    status: Literal["success", "error"] = Field(
        ...,
        description="Outcome of the watchlist operation.",
    )
    action: Literal["add", "remove", "list", "update", "preferences"] = Field(
        ...,
        description="Watchlist action performed.",
    )
    message: str = Field(
        ...,
        description="Human-readable summary of the operation result.",
    )
    item: Optional[WatchlistItem] = Field(
        default=None,
        description="The affected watchlist item, when applicable.",
    )
    watchlist: list[WatchlistItem] = Field(
        default_factory=list,
        description="Current full list of watchlist items in session state.",
    )
    total_count: int = Field(
        default=0,
        ge=0,
        description="Total number of movies currently in the watchlist.",
    )
