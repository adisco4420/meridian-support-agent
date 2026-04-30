# Meridian Electronics Support Agent — OpenAI Agents SDK + Remote MCP + OpenRouter

An AI-powered customer support chatbot for **Meridian Electronics** (monitors, keyboards,
printers, networking gear, accessories). The agent uses the **OpenAI Agents SDK** to
orchestrate calls to a **remote MCP server** that exposes the company's internal business
services, with **OpenRouter** as the LLM backend.

## Architecture

```
User (browser / API client)
        │
        ▼
┌─────────────────────────┐
│   FastAPI App           │
│   POST /chat            │  ← REST chat endpoint (multi-turn, session-aware)
│   GET  /health          │  ← Health check
│   GET  /             │  ← Chat UI (static/index.html)
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  OpenAI Agents SDK  (Runner)            │
│                                         │
│  Agent: MeridianSupportAgent            │
│  ├── model: OpenAIChatCompletionsModel  │
│  │          → OpenRouter base_url       │
│  │          → openai/gpt-4o-mini        │
│  └── mcp_servers: [MCPServerStreamableHttp]
└──────────────┬──────────────────────────┘
               │  list_tools() + call_tool()
               ▼
┌────────────────────────────────────────────────────┐
│  Remote MCP Server (StreamableHTTP)                │
│  https://order-mcp-74afyau24q-uc.a.run.app/mcp    │
│                                                    │
│  Product tools:                                    │
│  ├── list_products    browse catalog by category   │
│  ├── get_product      details + stock by SKU       │
│  └── search_products  keyword product search       │
│                                                    │
│  Customer & Order tools:                           │
│  ├── get_customer         look up customer by ID   │
│  ├── verify_customer_pin  authenticate via email+PIN│
│  ├── list_orders          order history            │
│  ├── get_order            order details + items    │
│  └── create_order         place a new order        │
└────────────────────────────────────────────────────┘
```

### How the Agents SDK loop works

1. `Runner.run()` calls `list_tools()` on the remote MCP server → gets tool schemas
2. Sends the user message + tool schemas to the model via OpenRouter
3. Model returns tool call(s) → SDK calls `call_tool()` on the MCP server
4. Tool results are fed back to the model
5. Loop repeats until the model produces a final text response

Zero agentic loop code written — the SDK handles all of it.

## Project Structure

```
support-agent-mcp/
├── main.py              # Entry point (uvicorn)
├── config.py            # Pydantic-settings config
├── pyproject.toml       # uv project + deps
├── .env.example         # Environment variable template
├── agent/
│   ├── __init__.py
│   └── runner.py        # OpenAI Agents SDK runner + system prompt
├── api/
│   ├── __init__.py
│   └── app.py           # FastAPI app + chat endpoint + UI
├── static/
│   └── index.html       # Demo chat UI
├── labs/
│   └── mcp.ipynb        # Exploration notebook (MCP tool discovery)
└── tests/
    └── test_tools.py    # API-level smoke tests
```

## Setup

```bash
# 1. Install deps
uv sync

# 2. Configure environment
cp .env.example .env
# Edit .env — add your OPENROUTER_API_KEY

# 3. Run
uv run python main.py
# Open http://localhost:8000
```

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENROUTER_API_KEY` | ✅ | — | Your OpenRouter API key |
| `OPENROUTER_MODEL` | | `openai/gpt-4o-mini` | Any OpenRouter model slug |
| `MCP_SERVER_URL` | | `https://order-mcp-74afyau24q-uc.a.run.app/mcp` | Remote MCP server endpoint |
| `APP_ENV` | | `development` | Set to `production` on deploy |
| `SITE_URL` | | `http://localhost:8000` | Used for OpenRouter attribution header |

## Available MCP Tools

| Tool | Description |
|---|---|
| `list_products` | Browse catalog; filter by category or active status |
| `get_product` | Full details (price, stock, specs) by SKU e.g. `MON-0054` |
| `search_products` | Case-insensitive keyword search across name + description |
| `get_customer` | Look up customer account by UUID |
| `verify_customer_pin` | Authenticate customer with email + 4-digit PIN |
| `list_orders` | Order history; filter by customer ID or status |
| `get_order` | Full order details including all line items |
| `create_order` | Place a new order (decrements inventory atomically) |

Product categories: `Computers`, `Monitors`, `Keyboards`, `Printers`, `Networking`, `Accessories`

Order statuses: `draft`, `submitted`, `approved`, `fulfilled`, `cancelled`

## API Reference

### `POST /chat`
```json
{ "message": "Show me your monitors", "session_id": "user-abc" }
```
```json
{ "reply": "We carry a range of monitors...", "session_id": "user-abc" }
```

### `GET /health`
```json
{
  "status": "ok",
  "env": "development",
  "model": "openai/gpt-4o-mini",
  "mcp_server": "https://order-mcp-74afyau24q-uc.a.run.app/mcp"
}
```

### `DELETE /chat/{session_id}`
Clears the conversation history for a session.

## Authentication Flow

The agent enforces customer verification before order placement or order history access:

```
1. Customer: "I'd like to place an order"
2. Agent: "I'll need to verify your identity. What's your email address?"
3. Customer: "jane@example.com"
4. Agent: calls verify_customer_pin(email, pin) → authenticated
5. Agent: "Verified! What would you like to order?"
6. Customer: "One MON-0054 monitor"
7. Agent: calls get_product("MON-0054") → confirms price/stock
8. Agent: "That's the 27\" 4K monitor at $349. Shall I place the order?"
9. Customer: "Yes"
10. Agent: calls create_order(...) → order confirmed
```

## Deploy on Render

1. Push to GitHub
2. New Web Service → connect repo
3. **Build command:** `uv sync`
4. **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Environment variables:
   - `OPENROUTER_API_KEY=sk-or-v1-...`
   - `APP_ENV=production`
   - `MCP_SERVER_URL=https://order-mcp-74afyau24q-uc.a.run.app/mcp`
   - `SITE_URL=https://your-app.onrender.com`

## Run tests

```bash
uv run pytest tests/ -v
```
