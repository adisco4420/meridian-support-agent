"""
FastAPI Application — Meridian Electronics Customer Support Agent

Exposes:
  /          → Chat UI (static/index.html)
  /chat      → REST chat endpoint (multi-turn, session-aware)
  /health    → Health check
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config import settings
from agent import run_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# In-memory session store (replace with Redis in production)
# ---------------------------------------------------------------------------

_sessions: dict[str, list[dict]] = {}


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Meridian Electronics Support Agent starting (env=%s, mcp=%s)",
        settings.app_env,
        settings.mcp_server_url,
    )
    yield
    logger.info("Meridian Electronics Support Agent shutting down")


app = FastAPI(
    title="Meridian Electronics Support Agent",
    description="AI support agent powered by OpenRouter + remote MCP tools",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class HealthResponse(BaseModel):
    status: str
    env: str
    model: str
    mcp_server: str


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — confirms the service is running."""
    return HealthResponse(
        status="ok",
        env=settings.app_env,
        model=settings.openrouter_model,
        mcp_server=settings.mcp_server_url,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the support agent.

    Supports multi-turn conversation via session_id.
    The agent calls the remote MCP server to look up products,
    authenticate customers, and manage orders.
    """
    if not settings.openrouter_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENROUTER_API_KEY is not configured.",
        )

    history = _sessions.setdefault(request.session_id, [])

    try:
        reply = await run_agent(request.message, history)
    except Exception as exc:
        logger.error("Agent error: %s", exc)
        raise HTTPException(status_code=500, detail="Agent failed to respond.") from exc

    return ChatResponse(reply=reply, session_id=request.session_id)


@app.delete("/chat/{session_id}")
async def clear_session(session_id: str):
    """Clear the conversation history for a session."""
    _sessions.pop(session_id, None)
    return {"cleared": True, "session_id": session_id}


# ---------------------------------------------------------------------------
# Chat UI (served at /)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the demo chat UI."""
    return FileResponse("static/index.html")
