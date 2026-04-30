"""
API-level smoke tests for the Meridian Electronics Support Agent.

These tests hit the FastAPI layer directly using httpx's ASGITransport,
without requiring a live server or a real OpenRouter/MCP connection.

Run with: uv run pytest tests/ -v
"""

import pytest
from httpx import AsyncClient, ASGITransport

from api.app import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


class TestHealth:
    async def test_health_returns_ok(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert "model" in body
        assert "mcp_server" in body

    async def test_health_mcp_server_is_remote(self, client):
        response = await client.get("/health")
        body = response.json()
        assert "order-mcp" in body["mcp_server"]


class TestSession:
    async def test_clear_nonexistent_session(self, client):
        response = await client.delete("/chat/no-such-session")
        assert response.status_code == 200
        assert response.json()["cleared"] is True

    async def test_chat_requires_api_key(self, client, monkeypatch):
        from config import settings
        monkeypatch.setattr(settings, "openrouter_api_key", "")

        response = await client.post(
            "/chat",
            json={"message": "Hello", "session_id": "test-session"},
        )
        assert response.status_code == 503
        assert "OPENROUTER_API_KEY" in response.json()["detail"]
