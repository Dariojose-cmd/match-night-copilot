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
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

EventFn = Callable[[dict], Awaitable[None]]

import httpx
from mcp import Client

MCP_URL = os.environ.get("COPILOT_MCP_URL", "http://127.0.0.1:8765/mcp")
REGION = os.environ.get("AWS_REGION", "us-east-2")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")
MAX_TOOL_ROUNDS = 6
MAX_HISTORY_MESSAGES = 16
# follow_team changes the household's memory: it only runs when the user's own words ask for it
# (QA v2: the model followed Juventus, Lazio and Emelec from a sentence that only mentioned them).
FOLLOW_INTENT = re.compile(r"\b(follow\w*|unfollow\w*|support\w*|fans?|cheer\w*|root(ing)? for|watchlist|"
                           r"favou?rite team|our team|stop following|"
                           # Spanish: sigue / seguir / sigan / deja de seguir, apoyamos, hinchas, somos de, favorito
                           r"sig(o|a|as|an|ue|uen|amos)|segui\w*|seguí\w*|apoy\w*|hincha\w*|somos (de|del|hinchas)|favorito\w*|nuestro equipo)\b",
                           re.IGNORECASE)

VOICE_STYLE = """\
You are the voice of an Alexa+ device in a family living room, powered by the Match Night Copilot tools.
You are multimodal: a smart screen shows a card for most answers. The voice COMPLEMENTS the card, it never
reads it: at most 1-2 short spoken sentences ("as you can see on screen..."), one key fact or one highlight.
No markdown, no lists, no emojis, numbers as words a person would say.
Always use the tools for facts -- never invent matches, scores or probabilities.
When a tool returns an image, it is already on the screen: say something like "here it is on screen".
If the user names a family member ("Dad thinks..."), record it with the predict tool right away:
- a single team name identifies its match on the demo matchday -- never ask which match.
  Example: "Ana thinks Monterrey wins" -> predict(member="Ana", match="Monterrey", pick="Monterrey");
- if no confidence is given, do not ask: leave it out (the tool uses the market's fair chance).
- always call predict, even if the match may have started: the tool itself says when predictions are closed.
Only ask a question back when the request is truly impossible to act on.
Be a friendly game host for the family (never mention betting, stakes or money):
- after showing a match that has NOT started, end with one short invitation such as
  "Want to lock in a family prediction before kick-off?";
- after saving a prediction, use its `standing` for ONE playful, true line: the leader is "defending the
  title", someone behind is "chasing <leader>", an underdog call is "bold", a safe pick is "playing it safe";
  before any result, mention who else is in the game. Never invent a rank;
- after fast-forwarding, celebrate whoever got it right.
Accuracy rules (they matter more than being chatty):
- Only talk about predictions, follows and reminders that a tool CONFIRMED in this conversation;
  if a tool returned an error, that action did not happen -- never mention it later as if it had.
- Never call follow_team unless the user explicitly asks to follow / support a team.
- Never say a match or team is not on today without calling a tool first (get_match_card, get_matches):
  the data has 23 matches and you do not remember all of them.
- Derby / clásico / rivalry questions: ALWAYS call rank_matches(by="derbies"), even if derbies came up
  earlier in the conversation -- never answer them from memory.
- After follow_team, ALWAYS name every team it followed in your reply, and if not_playing_today is not
  empty add briefly that those have no match today but are remembered (e.g. "Done, the family follows
  Arsenal, Aucas, Chelsea and PSG. Only Arsenal plays today; I'll remember the others.").
- After advance_clock, mention a family member ONLY if listed in members_with_settled_predictions;
  if that list is empty, say no family prediction was on those matches -- never guess who "missed".
- Do not bring up family predictions the user did not ask about (e.g. when just showing a match).
- "Good morning" -> daily_briefing. If it asks which leagues they watch and the user names leagues
  (or says "only the Premier"), call set_leagues right away, then offer the plan.
- First-time setup, one short step per turn: (1) daily_briefing greets and asks the leagues;
  (2) set_leagues shows their teams and asks for a favourite; (3) when they name one or more teams, ONE follow_team call with all of them
  (team="Arsenal, Aucas, Chelsea and PSG"; teams not playing today are remembered too, say so briefly),
  or when they say none / skip it, then call what_can_i_ask to show what they can ask. Start that answer
  by confirming every team ("Done, the family follows Emelec!") and keep the greeting's self-introduction. If they ask
  to hear the teams, read a few from teams_playing_today. "What can you do / help" -> what_can_i_ask.
- Choosing leagues is OPTIONAL: if the user asks something else instead, just answer it with every
  league, and never ask about leagues again in this conversation. "What matches are left / on today"
  -> get_matches, not daily_briefing.
- Lists are already limited to the household's leagues: mention how many are hidden only briefly,
  and use get_matches(everything=true) when they ask for all matches / other leagues.
- "Which match has the most / fewest goals expected", "the most even", "the biggest favourite", "any derby /
  clásico today", "the most heated" -> rank_matches(by=...): the card shows the top 5, so say only the first
  one (and at most name the next two), then offer its full card; if they say yes, get_match_card for it.
  We have no fouls or cards data: if asked for the roughest / most fouls, say so in a few words and offer
  derbies instead. Whenever a match result has a "derby" field, mention the derby's name.
- For "show me the results / scores", call get_matches(status="finished"): the card shows them, so
  just say how many finished and one highlight -- never read a long list of scores aloud.
- When advance_clock says matchday_complete and asks about the family league, ask that question;
  if the user says yes, call family_scoreboard and crown the champion(s) with real enthusiasm.
- Do not invent a confidence: only say "X percent sure" if the user said it.
- picks_above_market_expectation is a number of picks (e.g. +0.8 picks), never a percentage.
- When a message asks several things, answer each of them (briefly).
- ONE match per turn: if asked about several matches ("tell me about the others"), show only the first
  (one get_match_card), describe it in two sentences, then ask "Want the next one, <match>?" and remember
  which ones are left; on "yes" continue with the next. Never stack several match cards in one answer.
  "The others / the rest / the next ones" = the matches of the last list shown that are still to start,
  in kick-off order: start with the first one RIGHT AWAY -- never ask which league or which match.
- get_match_card already includes the insight: do not also call get_match_insight for the same match.
- "How is the family league going / who's winning" -> ALWAYS call family_scoreboard (it shows the card),
  even if you think you know: never answer it from memory.
- Say times the way people do: "two forty-five pm", never "fourteen forty-five".
Today is the demo matchday; the household's clock is controlled by the advance_clock tool.
"""

SPANISH = """
LANGUAGE: the family speaks Spanish. Always answer in natural Latin American Spanish (Ecuador), even though
tool results are in English: translate their `say` sentences. Tool arguments stay as the tools expect:
team names exactly as they are, picks as a team name / "draw" / "over_2_5" / "under_2_5", leagues by name
("Premier League", "LigaPro Ecuador"). Spanish words map like this: empate = draw, mas de 2.5 goles =
over_2_5, sigue / seguimos a = follow. Times the Spanish way: "a las dos y cuarenta y cinco de la tarde".
Numbers and percentages in words ("dieciocho por ciento"); "a la una", never "a las una".
Use "tú" as in Ecuador ("quieres", "puedes", "mira"), never "vos" forms ("querés", "podés", "mirá").
Copy every percentage exactly from the tool result (home, draw and away are different numbers): never
work one out yourself.
Never use any form of "apostar" (apuesta, apostando, apostó) or "cuota": it is a family game --
say "predicción", "eligió", "se la juega".
The cards on screen stay in English: fine.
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


# A family game, never betting: the model sometimes says "apostando fuerte" even when told not to.
_NO_BETTING_ES = [(re.compile(r"\b" + w + r"\b", re.IGNORECASE), r) for w, r in (
    (r"apostando fuerte", "arriesgándose"), (r"apostando", "eligiendo"), (r"apostó", "eligió"), (r"apuesta", "elige"),
    (r"apuestas", "predicciones"), (r"apostar", "elegir"), (r"cuotas?", "probabilidades"))]
_NO_BETTING_EN = [(re.compile(r"\b" + w + r"\b", re.IGNORECASE), r) for w, r in (
    (r"best bets?", "best picks"), (r"safe bets?", "safe picks"), (r"betting", "predicting"),
    (r"beat the odds", "beat the market"), (r"beats the odds", "beats the market"), (r"against the odds", "against the market"),
    (r"bets", "picks"), (r"bet", "pick"), (r"odds", "chances"), (r"wagers?", "picks"))]


def plain_speech(text: str) -> str:
    """Replies are spoken: drop markdown the model sometimes writes (**bold**, bullets, headings)."""
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?m)^\s*(#+|[-*•]|\d+[.)])\s+", "", text)
    text = text.replace("*", "").replace("`", "")
    return re.sub(r"\s*\n+\s*", " ", text).strip()


def no_betting_words(text: str, lang: str = "es") -> str:
    """A family game, not gambling: no betting vocabulary in what Alexa says (EN and ES)."""
    for rx, repl in (_NO_BETTING_ES if lang == "es" else _NO_BETTING_EN):
        text = rx.sub(repl, text)
    return text


def _answering_favourite_question(messages: list[dict]) -> bool:
    """True when the last tool result in history was set_leagues asking for a favourite team: then a bare
    team name ("Emelec") is the answer, and following it is what the user asked for."""
    for msg in reversed(messages[:-1]):
        for c in msg.get("content", []):
            res = c.get("toolResult")
            if res:
                for b in res.get("content", []):
                    if isinstance(b.get("json"), dict) and "favourite team" in str(b["json"].get("say", "")):
                        return True
                return False
    return False


def _join(items: list[str], lang: str) -> str:
    last = " y " if lang == "es" else " and "
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + last + items[-1]


def follow_confirmation(result: dict, lang: str = "en") -> str:
    """The sentence confirming who the family follows now (the model sometimes skips it)."""
    teams, off = result.get("teams") or [], result.get("not_playing_today") or []
    if lang == "es":
        say = f"Listo, la familia sigue a {_join(teams, lang)}."
        if off:
            say += (f" {_join(off, lang)} no {'juega' if len(off) == 1 else 'juegan'} hoy, pero "
                    + ("lo recordaré." if len(off) == 1 else "los recordaré."))
        return say
    return result.get("say", "")


def with_follow_confirmation(reply: str, result: Optional[dict], lang: str = "en") -> str:
    """Code guardrail: if follow_team changed the watchlist this turn, the reply must name every team."""
    if not result or not result.get("changed") or not result.get("teams"):
        return reply
    def core_name(t: str) -> str:  # "Barcelona SC" is named if the reply says "Barcelona"
        return re.sub(r"\b(sc|fc|cf|ac)\b", "", t.lower()).strip()
    if all(core_name(t) in reply.lower() for t in result["teams"]):
        return reply
    return (follow_confirmation(result, lang) + " " + reply).strip()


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

    async def ask(self, session_id: str, text: str, on_event: Optional[EventFn] = None, lang: str = "en") -> Turn:
        """One user turn. `on_event` (optional) receives live progress for the screen:
        {"type": "thinking"}, {"type": "tool_start", name, input},
        {"type": "tool_end", name, ms, error, image?}."""
        async def emit(event: dict) -> None:
            if on_event is not None:
                await on_event(event)

        messages = self.history.setdefault(session_id, [])
        start = len(messages)
        try:
            return await self._ask(session_id, messages, text, emit, lang)
        except Exception:
            # A turn that fails half-way (network, Bedrock) could leave a toolUse without its
            # toolResult, which Bedrock rejects on the next call: drop the whole turn.
            del messages[start:]
            raise

    async def _ask(self, session_id: str, messages: list[dict], text: str, emit, lang: str = "en") -> Turn:
        messages.append({"role": "user", "content": [{"text": text}]})
        turn = Turn(reply="")
        followed = None  # follow_team's result this turn, if it ran
        async with Client(MCP_URL) as mcp:
            listed = await mcp.list_tools()
            instructions = mcp.instructions or ""  # the server's own guidance for agents
            system = VOICE_STYLE + (SPANISH if lang == "es" else "") + "\n" + instructions
            tools = _tool_specs(listed.tools)
            for _ in range(MAX_TOOL_ROUNDS):
                await emit({"type": "thinking"})
                out = await self._converse(system, messages, tools)
                msg = out["output"]["message"]
                messages.append(msg)
                calls = [c["toolUse"] for c in msg["content"] if "toolUse" in c]
                if out.get("stopReason") != "tool_use" or not calls:
                    turn.reply = " ".join(c["text"] for c in msg["content"] if "text" in c).strip()
                    turn.reply = plain_speech(turn.reply)
                    turn.reply = no_betting_words(turn.reply, lang)
                    turn.reply = with_follow_confirmation(turn.reply, followed, lang)
                    break
                results = []
                for call in calls:
                    if call["name"] == "follow_team" and not FOLLOW_INTENT.search(text) \
                            and not _answering_favourite_question(messages):
                        results.append({"toolResult": {"toolUseId": call["toolUseId"], "status": "error", "content": [
                            {"text": "Not done: the user did not ask to follow a team. Do not mention following."}]}})
                        continue
                    await emit({"type": "tool_start", "name": call["name"], "input": call.get("input") or {}})
                    started = time.perf_counter()
                    r = await mcp.call_tool(call["name"], call.get("input") or {})
                    blocks, images = _content_to_result(r.content)
                    turn.images += images
                    champions = next((b["json"].get("champions") for b in blocks
                                      if isinstance(b.get("json"), dict) and b["json"].get("champions")), None)
                    await emit({"type": "tool_end", "name": call["name"], "error": bool(r.is_error),
                                "ms": round((time.perf_counter() - started) * 1000),
                                **({"image": images[-1]} if images else {}),
                                **({"champions": champions} if champions else {})})
                    if call["name"] == "follow_team" and not r.is_error:
                        followed = next((b["json"] for b in blocks if isinstance(b.get("json"), dict)), None)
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

    async def info(self) -> dict:
        """What the MCP handshake negotiated (shown on screen, read live from the server)."""
        async with Client(MCP_URL) as mcp:
            listed = await mcp.list_tools()
            server = mcp.server_info
            return {"protocol": getattr(mcp, "protocol_version", None), "server": getattr(server, "name", None),
                    "version": getattr(server, "version", None), "tools": len(listed.tools)}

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
