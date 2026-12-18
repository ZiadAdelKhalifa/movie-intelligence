"""Smoke tests for the FastAPI web server (health, UI, and missing-key guard)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health_endpoint_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "agent": "criticus_cut_director"}


def test_index_serves_chat_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Criticus Cut" in resp.text


def test_chat_returns_503_when_no_api_key_configured(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    resp = client.post("/api/chat", json={"message": "Recommend a sci-fi movie"})
    assert resp.status_code == 503
