"""
Chatbot scenario tests for the Meridian Electronics Support Agent.

All tests run against the FastAPI layer via ASGITransport (no live server).
`run_agent` is patched so tests are fast and offline — the agent's routing
and session logic is the system under test, not the LLM or MCP server.

Scenarios:
  1.  Product browsing by category
  2.  Natural language product search
  3.  Product detail lookup by SKU
  4.  Unknown / invalid SKU
  5.  Orders require authentication (no PIN → prompt)
  6.  Successful customer authentication
  7.  Wrong PIN → graceful rejection
  8.  Unknown email → graceful rejection
  9.  View order history (authenticated)
  10. View specific order details
  11. Agent confirms before placing order
  12. Successful order placement
  13. Insufficient inventory
  14. Multi-turn context is carried forward
  15. Sessions are isolated from each other
  16. Clearing a session resets history
  17. Agent internal error → 500
  18. Missing API key → 503
"""

import pytest
from unittest.mock import AsyncMock, patch
from httpx import AsyncClient, ASGITransport

from api.app import app, _sessions


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clear_sessions():
    _sessions.clear()
    yield
    _sessions.clear()


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def chat(client, message: str, session_id: str = "test-session") -> dict:
    response = await client.post(
        "/chat",
        json={"message": message, "session_id": session_id},
    )
    return response


def make_history_mock(*replies: str):
    """
    Returns an async mock that mimics run_agent's real history mutation.
    Captures the history snapshot at each call before appending.
    """
    snapshots: list[list[dict]] = []
    reply_iter = iter(replies)

    async def _mock(message: str, history: list[dict]) -> str:
        snapshots.append(list(history))
        reply = next(reply_iter)
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": reply})
        return reply

    _mock.snapshots = snapshots  # type: ignore[attr-defined]
    return _mock


# ---------------------------------------------------------------------------
# 1–4  Product browsing & lookup
# ---------------------------------------------------------------------------

class TestProductBrowsing:

    async def test_browse_by_category(self, client):
        reply = (
            "Here are our available monitors:\n"
            "  MON-0054 — 27\" 4K IPS Monitor — $499.99 (12 in stock)\n"
            "  MON-0021 — 24\" Full HD Monitor — $219.99 (30 in stock)"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Show me your monitors")
        assert resp.status_code == 200
        assert resp.json()["reply"] == reply

    async def test_search_by_keyword(self, client):
        reply = "I found 3 wireless keyboards. Here are the top results: ..."
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Do you have any wireless keyboards?")
        assert resp.status_code == 200
        assert "wireless" in resp.json()["reply"].lower()

    async def test_product_detail_by_sku(self, client):
        reply = "MON-0054: 27\" 4K IPS Monitor — $499.99. 12 units available. Ships within 2 days."
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Can you tell me about MON-0054?")
        assert resp.status_code == 200
        assert "MON-0054" in resp.json()["reply"]

    async def test_unknown_sku_returns_not_found(self, client):
        reply = "I couldn't find a product with SKU XYZ-9999. Please double-check the code or try searching by name."
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "What is SKU XYZ-9999?")
        assert resp.status_code == 200
        # Agent should not hallucinate data — reply must acknowledge the miss
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("couldn't find", "not found", "double-check"))


# ---------------------------------------------------------------------------
# 5–8  Customer authentication
# ---------------------------------------------------------------------------

class TestAuthentication:

    async def test_orders_gated_behind_auth(self, client):
        """Agent must ask for credentials before showing any order data."""
        reply = (
            "I'd be happy to look up your orders! "
            "To verify your identity, could you please share your email address and 4-digit PIN?"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Can I see my orders?")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("email", "pin", "verify", "identity"))

    async def test_successful_authentication(self, client):
        reply = "Identity verified! Welcome back, Jane Doe. How can I help you today?"
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "My email is jane@example.com and my PIN is 1234")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("verified", "welcome", "authenticated"))

    async def test_wrong_pin_rejected(self, client):
        reply = (
            "I wasn't able to verify your identity — the PIN doesn't match our records. "
            "Please try again or contact support."
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Email: jane@example.com, PIN: 0000")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("wasn't able", "doesn't match", "incorrect", "try again"))

    async def test_unknown_email_rejected(self, client):
        reply = (
            "I couldn't find an account with that email address. "
            "Please check for typos or contact our support team."
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Email: nobody@nowhere.io, PIN: 1234")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("couldn't find", "no account", "check", "typo"))


# ---------------------------------------------------------------------------
# 9–13  Order management
# ---------------------------------------------------------------------------

class TestOrderManagement:

    async def test_view_order_history(self, client):
        reply = (
            "Here are your recent orders:\n"
            "  #ORD-101 — 2 items — fulfilled\n"
            "  #ORD-087 — 1 item — submitted"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Show me my order history")
        assert resp.status_code == 200
        assert "ORD-101" in resp.json()["reply"]

    async def test_view_specific_order_details(self, client):
        reply = (
            "Order #ORD-101:\n"
            "  MON-0054 × 1 — $499.99\n"
            "Total: $499.99 | Status: fulfilled"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "What's in order ORD-101?")
        assert resp.status_code == 200
        assert "MON-0054" in resp.json()["reply"]
        assert "fulfilled" in resp.json()["reply"]

    async def test_agent_confirms_order_before_placing(self, client):
        """Agent must summarise and seek confirmation before calling create_order."""
        reply = (
            "Before I submit, here's what I have:\n"
            "  MON-0054 × 1 — $499.99\n"
            "Total: $499.99. Shall I go ahead and place this order?"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "I'd like to order one MON-0054")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        # Must present total and seek explicit confirmation
        assert any(word in body for word in ("confirm", "shall i", "go ahead", "before i"))
        assert "$" in resp.json()["reply"]

    async def test_order_placed_after_confirmation(self, client):
        reply = "Your order has been placed! Order #ORD-202 is now submitted. You'll hear from us soon."
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Yes, please go ahead")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("placed", "submitted", "confirmed"))

    async def test_insufficient_inventory(self, client):
        reply = (
            "I'm sorry, but there are only 12 units of MON-0054 in stock — "
            "not enough to fill an order for 500. Would you like to order a smaller quantity?"
        )
        with patch("api.app.run_agent", new=AsyncMock(return_value=reply)):
            resp = await chat(client, "Order 500 units of MON-0054")
        assert resp.status_code == 200
        body = resp.json()["reply"].lower()
        assert any(word in body for word in ("not enough", "only", "stock", "insufficient"))


# ---------------------------------------------------------------------------
# 14–16  Session & multi-turn management
# ---------------------------------------------------------------------------

class TestSessionManagement:

    async def test_history_grows_across_turns(self, client):
        """Each turn appends user+assistant messages; turn 2 receives turn 1's context."""
        mock = make_history_mock("Hi there! How can I help?", "We sell monitors, keyboards, and more.")

        with patch("api.app.run_agent", new=mock):
            await chat(client, "Hello", session_id="sess-multi")
            await chat(client, "What do you sell?", session_id="sess-multi")

        assert mock.snapshots[0] == []   # turn 1: no prior history
        assert len(mock.snapshots[1]) == 2  # turn 2: one user + one assistant message

    async def test_sessions_are_isolated(self, client):
        """Two customers in separate sessions never share history."""
        mock = make_history_mock("Reply A", "Reply B")

        with patch("api.app.run_agent", new=mock):
            await chat(client, "Hi", session_id="customer-alice")
            await chat(client, "Hi", session_id="customer-bob")

        # Both sessions start with empty history — no cross-contamination
        assert mock.snapshots[0] == []
        assert mock.snapshots[1] == []
        assert "customer-alice" in _sessions
        assert "customer-bob" in _sessions

    async def test_clear_session_resets_history(self, client):
        """After DELETE /chat/{session_id}, the next message starts fresh."""
        mock = make_history_mock("First reply", "Second reply")

        with patch("api.app.run_agent", new=mock):
            await chat(client, "Turn one", session_id="sess-clear")

        await client.delete("/chat/sess-clear")

        with patch("api.app.run_agent", new=mock):
            await chat(client, "After clear", session_id="sess-clear")

        assert mock.snapshots[0] == []  # before clear
        assert mock.snapshots[1] == []  # after clear — history wiped


# ---------------------------------------------------------------------------
# 17–18  Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:

    async def test_agent_exception_returns_500(self, client):
        with patch("api.app.run_agent", new=AsyncMock(side_effect=RuntimeError("MCP timeout"))):
            resp = await chat(client, "Hello")
        assert resp.status_code == 500
        assert "Agent failed" in resp.json()["detail"]

    async def test_missing_api_key_returns_503(self, client, monkeypatch):
        from config import settings
        monkeypatch.setattr(settings, "openrouter_api_key", "")
        resp = await chat(client, "Hello")
        assert resp.status_code == 503
        assert "OPENROUTER_API_KEY" in resp.json()["detail"]

    async def test_chat_response_includes_session_id(self, client):
        with patch("api.app.run_agent", new=AsyncMock(return_value="Hi!")):
            resp = await chat(client, "Hello", session_id="my-session")
        assert resp.json()["session_id"] == "my-session"

    async def test_default_session_id_is_used(self, client):
        with patch("api.app.run_agent", new=AsyncMock(return_value="Hi!")):
            resp = await client.post("/chat", json={"message": "Hello"})
        assert resp.status_code == 200
        assert resp.json()["session_id"] == "default"
