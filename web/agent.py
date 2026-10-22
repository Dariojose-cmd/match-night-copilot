"""The Alexa+ simulation's brain: Claude on Amazon Bedrock driving our MCP server.

Flow for every user utterance:
  1. Connect to the Match Night Copilot MCP server (Streamable HTTP) as a real
     MCP client, read its instructions and tool list.
  2. Offer those tools to Claude (Bedrock Converse API, tool use).
  3. Loop: Claude asks for tools -> we call them over MCP -> results go back to
     Claude, until it answers. Images returned by tools (match cards, the
     family league) are shown on the screen; Claude is told they are on screen.

Auth: a Bedrock API key in AWS_BEARER_TOKEN_BEDROCK (no AWS SDK needed).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import httpx
from mcp import Client

MCP_URL = os.environ.get("COPILOT_MCP_URL", "http://127.0.0.1:8765/mcp")
REGION = os.environ.get("AWS_REGION", "us-east-2")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 16

VOICE_STYLE = """\
You are the voice of an Alexa+ device in a family living room, powered by the Match Night Copilot tools.
Answer in at most 2-3 short spoken sentences: no markdown, no lists, no emojis, numbers as words a person would say.
Always use the tools for facts -- never invent matches, scores or probabilities.
When a tool returns an image, it is already on the screen: say something like "here it is on screen".
If the user names a family member ("Dad thinks..."), record it with the predict tool right away:
- a single team name identifies its match on the demo matchday -- never ask which match;
- if no confidence is given, do not ask: leave it out (the tool uses the market's fair chance).
Only ask a question back when the request is truly impossible to act on.
Today is the demo matchday; the household's clock is controlled by the advance_clock tool.
"""


@dataclass
class Turn:
    reply: str
    images: list[str] = field(default_factory=list)      # data: URLs
    tools: list[dict] = field(default_factory=list)      # [{name, input, error}]


def _tool_specs(tools) -> list[dict]:
    return [{"toolSpec": {"name": t.name, "description": (t.description or "")[:1000],
                          "inputSchema": {"json": t.input_schema if hasattr(t, "input_schema") else t.inputSchema}}}
            for t in tools]


def _content_to_result(content) -> tuple[list[dict], list[str]]:
    """MCP tool content -> (Bedrock toolResult blocks, screen images)."""
    blocks, images = [], []
    for item in content:
        kind = getattr(item, "type", "")
        if kind == "text":
            try:
                blocks.append({"json": json.loads(item.text)})
            except (ValueError, TypeError):
                blocks.append({"text": item.text})
        elif kind == "image":
            mime = getattr(item, "mime_type", None) or getattr(item, "mimeType", "image/png")
            images.append(f"data:{mime};base64,{item.data}")
            blocks.append({"text": "[An image was shown on the household screen.]"})
    return blocks or [{"text": "(no content)"}], images


class Agent:
    def __init__(self) -> None:
        token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not token:
            raise RuntimeError("Set AWS_BEARER_TOKEN_BEDROCK (Bedrock API key) -- see .env.example")
        self._http = httpx.AsyncClient(
            base_url=f"https://bedrock-runtime.{REGION}.amazonaws.com",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=60,
        )
        self.history: dict[str, list[dict]] = {}

    async def _converse(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        r = await self._http.post(f"/model/{MODEL_ID}/converse", json={
            "system": [{"text": system}], "messages": messages, "toolConfig": {"tools": tools},
            "inferenceConfig": {"maxTokens": 400, "temperature": 0.3},
        })
        if r.status_code != 200:
            raise RuntimeError(f"Bedrock error {r.status_code}: {r.text[:300]}")
        return r.json()

    async def ask(self, session_id: str, text: str) -> Turn:
        messages = self.history.setdefault(session_id, [])
        messages.append({"role": "user", "content": [{"text": text}]})
        turn = Turn(reply="")
        async with Client(MCP_URL) as mcp:
            listed = await mcp.list_tools()
            instructions = mcp.instructions or ""  # the server's own guidance for agents
            system = VOICE_STYLE + "\n" + instructions
            tools = _tool_specs(listed.tools)
            for _ in range(MAX_TOOL_ROUNDS):
                out = await self._converse(system, messages, tools)
                msg = out["output"]["message"]
                messages.append(msg)
                calls = [c["toolUse"] for c in msg["content"] if "toolUse" in c]
                if out.get("stopReason") != "tool_use" or not calls:
                    turn.reply = " ".join(c["text"] for c in msg["content"] if "text" in c).strip()
                    break
                results = []
                for call in calls:
                    r = await mcp.call_tool(call["name"], call.get("input") or {})
                    blocks, images = _content_to_result(r.content)
                    turn.images += images
                    turn.tools.append({"name": call["name"], "input": call.get("input") or {},
                                       "error": bool(r.is_error)})
                    results.append({"toolResult": {"toolUseId": call["toolUseId"], "content": blocks,
                                                   **({"status": "error"} if r.is_error else {})}})
                messages.append({"role": "user", "content": results})
            else:
                turn.reply = "Sorry, that took too many steps. Could you ask again more simply?"
        self.history[session_id] = _trim(messages)
        return turn

    async def reset(self) -> None:
        """Demo restart: the MCP server's reset_demo tool, and a fresh conversation."""
        async with Client(MCP_URL) as mcp:
            await mcp.call_tool("reset_demo", {})
        self.history.clear()

    async def clock(self) -> str:
        """Current demo time, for the screen's status bar."""
        async with Client(MCP_URL) as mcp:
            r = await mcp.call_tool("get_matches", {})
            for item in r.content:
                if getattr(item, "type", "") == "text":
                    try:
                        return json.loads(item.text).get("now", "")
                    except ValueError:
                        pass
        return ""


def _trim(messages: list[dict]) -> list[dict]:
    """Keep the last messages, starting at a plain user turn (never orphan a toolResult)."""
    if len(messages) <= MAX_HISTORY_MESSAGES:
        return messages
    cut = messages[-MAX_HISTORY_MESSAGES:]
    while cut and not (cut[0]["role"] == "user" and any("text" in c for c in cut[0]["content"])):
        cut = cut[1:]
    return cut
