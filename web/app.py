"""Alexa+ simulation (web): an Echo Show-style screen with voice in and voice out.

Run:  python -m web.app        -> http://localhost:8080
(needs the MCP server running: python -m copilot.server)

The browser does speech recognition and speech synthesis (Web Speech API, which
only works on http://localhost or https); this backend runs the agent
(web/agent.py) so the Bedrock key never reaches the browser.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from web.agent import Agent

STATIC = Path(__file__).resolve().parent / "static"
agent: Agent | None = None


def _agent() -> Agent:
    global agent
    if agent is None:
        agent = Agent()
    return agent


async def index(request: Request) -> FileResponse:
    # no-store: a tab left open must never keep an old version of the demo (QA report, 21/10)
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


async def chat(request: Request) -> JSONResponse:
    body = await request.json()
    text = (body.get("text") or "").strip()
    session = body.get("session") or str(uuid.uuid4())
    if not text:
        return JSONResponse({"error": "empty request"}, status_code=400)
    try:
        turn = await _agent().ask(session, text, lang="es" if body.get("lang") == "es" else "en")
    except Exception as e:  # shown on screen, the demo keeps going
        return JSONResponse({"session": session, "reply": "Sorry, something went wrong on my side.",
                             "error": f"{type(e).__name__}: {e}"[:300], "images": [], "tools": []})
    return JSONResponse({"session": session, "reply": turn.reply, "images": turn.images, "tools": turn.tools})


async def chat_stream(request: Request) -> StreamingResponse:
    """Same as /api/chat, streamed as NDJSON so the screen can show every MCP tool
    call the moment it happens; the last line is {"type": "done", ...}."""
    body = await request.json()
    text = (body.get("text") or "").strip()
    session = body.get("session") or str(uuid.uuid4())
    lang = "es" if body.get("lang") == "es" else "en"
    queue: asyncio.Queue = asyncio.Queue()

    async def run() -> None:
        try:
            if not text:
                raise ValueError("empty request")
            turn = await _agent().ask(session, text, on_event=queue.put, lang=lang)
            await queue.put({"type": "done", "session": session, "reply": turn.reply, "images": turn.images,
                             "tools": turn.tools})
        except Exception as e:  # shown on screen, the demo keeps going
            await queue.put({"type": "done", "session": session, "reply": "Sorry, something went wrong on my side.",
                             "error": f"{type(e).__name__}: {e}"[:300], "images": [], "tools": []})

    async def lines():
        task = asyncio.create_task(run())
        try:
            while True:
                event = await queue.get()
                yield json.dumps(event) + "\n"
                if event["type"] == "done":
                    break
        finally:
            await task

    return StreamingResponse(lines(), media_type="application/x-ndjson")


async def info(request: Request) -> JSONResponse:
    try:
        return JSONResponse(await _agent().info())
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}"}, status_code=503)


async def clock(request: Request) -> JSONResponse:
    try:
        return JSONResponse({"now": await _agent().clock()})
    except Exception:
        return JSONResponse({"now": ""})


async def reset(request: Request) -> JSONResponse:
    try:
        await _agent().reset()
        return JSONResponse({"ok": True})
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}, status_code=500)


app = Starlette(routes=[
    Route("/", index),
    Route("/api/chat", chat, methods=["POST"]),
    Route("/api/chat/stream", chat_stream, methods=["POST"]),
    Route("/api/clock", clock),
    Route("/api/info", info),
    Route("/api/reset", reset, methods=["POST"]),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
])


def main() -> None:
    uvicorn.run(app, host=os.environ.get("WEB_HOST", "127.0.0.1"), port=int(os.environ.get("WEB_PORT", "8080")))


if __name__ == "__main__":
    main()
