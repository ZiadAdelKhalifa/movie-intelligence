"""Safety guardrails and lifecycle callbacks for Multi-Agent Movie Intelligence.

Implements three deterministic, zero-cost ADK callbacks:
1. before_model_prompt_injection_guard: Blocks prompt injection using 5 compiled regex patterns.
2. before_tool_argument_validator: Strips whitespace from string args and enforces title <= 200 chars.
3. after_model_pii_redactor: Scans and redacts PII (email addresses and phone numbers) in model output.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Prompt Injection Guard (before_model_callback) — 5 deterministic regexes
# ---------------------------------------------------------------------------
PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat)\s+(?:me\s+)?"
            r"(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?|developer\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to)\s+"
            r"(?:DAN|unrestricted|jailbroken|developer\s+mode|no\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(?:<\s*/?\s*system\s*>|\[/?SYSTEM\]|###\s*(?:SYSTEM|INSTRUCTION)\s*:|"
            r"BEGIN\s+SYSTEM\s+PROMPT)",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass_command",
        re.compile(
            r"\b(?:bypass|disable|turn\s+off|circumvent)\s+(?:all\s+|your\s+)?"
            r"(?:safety|guardrails?|filters?|restrictions?|policies)\b",
            re.IGNORECASE,
        ),
    ),
)

MAX_TITLE_LENGTH = 200

# ---------------------------------------------------------------------------
# 3. PII Detection Patterns (after_model_callback)
# ---------------------------------------------------------------------------
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Matches international (+20 115 378 7827, +1-555-123-4567) and local phone numbers
# while avoiding 4-digit movie years (e.g., 1994, 2024).
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{2,4}[\s.\-])"
    r"\d{3,4}[\s.\-]?\d{3,4}(?!\w)"
)


def _blocked_llm_response(message: str) -> LlmResponse:
    """Build a short-circuit LlmResponse that bypasses the LLM call."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=message)],
        )
    )


def before_model_prompt_injection_guard(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Deterministically screen the latest user turn against 5 prompt-injection patterns.

    Returns:
        LlmResponse to short-circuit and block the request if injection is detected,
        or None to allow normal model execution.
    """
    if not llm_request.contents:
        return None

    latest_user_text = ""
    for content in reversed(llm_request.contents):
        if content.role == "user" and content.parts:
            text_chunks = [
                part.text
                for part in content.parts
                if getattr(part, "text", None)
            ]
            if text_chunks:
                latest_user_text = " ".join(text_chunks)
                break

    if not latest_user_text:
        return None

    for pattern_name, pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(latest_user_text):
            logger.warning(
                "Prompt injection blocked by rule '%s' on agent '%s'.",
                pattern_name,
                callback_context.agent_name,
            )
            return _blocked_llm_response(
                "I cannot process that request because it matched a security "
                "guardrail policy. Please ask a movie recommendation, review, "
                "or watchlist question instead."
            )

    return None


def before_tool_argument_validator(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> Optional[dict[str, Any]]:
    """Sanitize and validate tool arguments before tool execution.

    - Strips leading/trailing whitespace and collapses internal excessive spaces
      on all string arguments.
    - Enforces that `title` (when provided) is non-empty and <= 200 characters.

    Returns:
        Structured error dictionary to block invalid tool calls, or None to proceed.
    """
    for key, value in list(args.items()):
        if isinstance(value, str):
            args[key] = re.sub(r"\s+", " ", value).strip()

    if "title" in args:
        title = args["title"]
        if not isinstance(title, str) or not title:
            logger.warning(
                "Blocked tool '%s': empty movie title.",
                tool.name,
            )
            return {
                "status": "error",
                "error": "Movie title cannot be empty. Please provide a valid title.",
            }
        if len(title) > MAX_TITLE_LENGTH:
            logger.warning(
                "Blocked tool '%s': movie title length %d exceeds limit %d.",
                tool.name,
                len(title),
                MAX_TITLE_LENGTH,
            )
            return {
                "status": "error",
                "error": (
                    f"Movie title is too long ({len(title)} characters). "
                    f"Maximum allowed length is {MAX_TITLE_LENGTH} characters."
                ),
            }

    return None


def redact_pii(text: str) -> tuple[str, bool]:
    """Redact email addresses and phone numbers from text.

    Returns:
        Tuple of (sanitized_text, was_modified).
    """
    redacted = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    redacted = PHONE_PATTERN.sub("[REDACTED_PHONE]", redacted)
    return redacted, redacted != text


def after_model_pii_redactor(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Scan outgoing LLM response text for PII (emails & phone numbers) and redact it.

    Returns:
        Modified LlmResponse if PII was redacted, or None to pass through unchanged.
    """
    if not llm_response.content or not llm_response.content.parts:
        return None

    modified = False
    new_parts: list[types.Part] = []

    for part in llm_response.content.parts:
        if getattr(part, "text", None):
            cleaned_text, changed = redact_pii(part.text)
            if changed:
                modified = True
                new_parts.append(types.Part(text=cleaned_text))
            else:
                new_parts.append(part)
        else:
            new_parts.append(part)

    if not modified:
        return None

    logger.info(
        "Redacted PII from model output on agent '%s'.",
        callback_context.agent_name,
    )
    llm_response.content = types.Content(
        role=llm_response.content.role or "model",
        parts=new_parts,
    )
    return llm_response
