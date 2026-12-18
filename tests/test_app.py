"""Smoke tests for the Gradio web app wrapper."""

from __future__ import annotations

import asyncio

import gradio as gr

from app import chat_turn, demo


def test_gradio_demo_instance_created():
    assert isinstance(demo, gr.Blocks)


def test_chat_turn_handles_empty_message():
    reply = asyncio.run(chat_turn("   "))
    assert "Please enter a message" in reply


def test_chat_turn_reports_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    reply = asyncio.run(chat_turn("Recommend a sci-fi movie"))
    assert "not configured" in reply
