
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from agents import (
    Agent,
    Runner,
    OpenAIChatCompletionsModel,
)
from agents.mcp import MCPServerStreamableHttp

from config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Langfuse — set env vars before importing langfuse.openai so the SDK picks
# them up at import time. Tracing is a no-op when credentials are absent.
# ---------------------------------------------------------------------------

if settings.langfuse_enabled:
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
    from langfuse.openai import AsyncOpenAI
    from langfuse import observe
else:
    from openai import AsyncOpenAI

    def observe(fn=None, **_kwargs):  # passthrough shim when Langfuse is disabled
        if fn is not None:
            return fn
        return lambda f: f


# ---------------------------------------------------------------------------
# OpenRouter client — drop-in via OpenAI-compatible base_url
# ---------------------------------------------------------------------------

_openrouter_client = AsyncOpenAI(
    api_key=settings.openrouter_api_key,
    base_url=settings.openrouter_base_url,
)


def _build_model() -> OpenAIChatCompletionsModel:
    """Build a model instance pointing at OpenRouter."""
    return OpenAIChatCompletionsModel(
        model=settings.openrouter_model,
        openai_client=_openrouter_client,
    )


SYSTEM_PROMPT = """You are a friendly and efficient AI customer support agent for Meridian Electronics, \
a company that sells computer products — monitors, keyboards, printers, networking gear, and accessories.

You have access to the following tools via an MCP server:

Product tools:
- list_products: browse the full catalog; filter by category (Computers, Monitors, Keyboards, Printers, Networking, Accessories)
- get_product: get price, stock, and specs for a specific product by SKU (e.g. "MON-0054")
- search_products: find products by keyword — use this for natural language product questions

Customer & order tools:
- get_customer: look up a customer account by customer ID (UUID)
- verify_customer_pin: authenticate a customer with their email + 4-digit PIN before sensitive operations
- list_orders: view a customer's order history; filter by status (submitted, approved, fulfilled, cancelled)
- get_order: get full order details including all line items
- create_order: place a new order for an authenticated customer

Guidelines:
- Always use tools to retrieve real data — never guess prices, stock levels, or order details.
- Authentication: always call verify_customer_pin before placing an order or viewing order history.
- Confirm order contents and total with the customer before calling create_order.
- If a customer asks about their orders, ask for their email to authenticate them first.
- For product searches, prefer search_products for natural language and list_products to browse by category.
- Be concise, warm, and professional.
- Format responses in plain readable text (not markdown).
"""


@asynccontextmanager
async def _mcp_server():
    """
    Connect to the remote Meridian Electronics MCP server via StreamableHTTP.

    The Agents SDK uses this connection to:
      1. list_tools()  — discover available tools + JSON schemas
      2. call_tool()   — execute tool calls during the agent loop
    """
    async with MCPServerStreamableHttp(
        name="MeridianElectronicsMCP",
        params={"url": settings.mcp_server_url},
        cache_tools_list=True,
    ) as server:
        yield server


@observe(name="meridian_support_agent")
async def run_agent(user_message: str, conversation_history: list[dict] | None = None) -> str:
    """
    Run the support agent for a single user turn.

    The OpenAI Agents SDK manages the full agentic loop automatically:
      - tool schema discovery from the MCP server
      - sending schemas + message to the model via OpenRouter
      - parsing and executing any tool calls via MCP
      - feeding results back until the model produces a final answer

    Args:
        user_message: The latest message from the user
        conversation_history: Prior turns [{role, content}, ...], mutated in-place

    Returns:
        The agent's final text response
    """
    if conversation_history is None:
        conversation_history = []

    async with _mcp_server() as server:
        agent = Agent(
            name="MeridianSupportAgent",
            instructions=SYSTEM_PROMPT,
            model=_build_model(),
            mcp_servers=[server],
            mcp_config={"convert_schemas_to_strict": False},
        )

        # Build input: inject history for multi-turn context
        if conversation_history:
            input_messages = list(conversation_history) + [
                {"role": "user", "content": user_message}
            ]
        else:
            input_messages = user_message

        result = await Runner.run(agent, input=input_messages)
        final_text = result.final_output or ""

        # Update conversation history for subsequent turns
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": final_text})

        logger.info(
            "Agent run | items=%d | output_len=%d",
            len(result.new_items),
            len(final_text),
        )
        return final_text


async def stream_agent(
    user_message: str,
    conversation_history: list[dict] | None = None,
) -> AsyncGenerator[str, None]:
    """
    Streaming wrapper. Yields the final response once the full agent loop
    completes. For true incremental streaming, use Runner.run_streamed().
    """
    reply = await run_agent(user_message, conversation_history)
    yield reply
