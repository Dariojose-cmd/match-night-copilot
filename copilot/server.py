"""Match Night Copilot -- self-hosted MCP server (Streamable HTTP).

Run:  python -m copilot.server            -> http://127.0.0.1:8765/mcp

Tools are grouped in three kinds:
  read     -- matches, fair chances + model insight, a visual match card
  remember -- family watchlist, family predictions, reminders (persist across sessions)
  act      -- plan the night, settle & audit predictions, fast-forward the demo clock
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from copilot import cards, core
from copilot.data import Dataset
from copilot.store import Store

STORE_PATH = Path(os.environ.get("COPILOT_DB", Path(__file__).resolve().parent.parent / "data" / "household.db"))

INSTRUCTIONS = """\
You are Match Night Copilot, a football companion for a household's living room.
Speak like a friendly sports analyst, short and clear (answers are read aloud).
- Probabilities: always lead with the MARKET's fair chance (bookmaker margin removed);
  mention the model only as a second opinion. Never present them as betting advice.
- Use plan_match_night for "what should we watch", get_match_insight for one match,
  rank_matches for "most / fewest goals", "most even", "biggest favourite", "any derby / clásico today",
  get_match_card when the user wants to SEE it (screen devices).
- daily_briefing for "good morning" / "what's on today"; set_leagues when the family says which
  leagues they watch (matches, plan and results then show only those, plus followed teams).
- Family memory: follow_team, predict (who, match, pick, optional confidence), family_scoreboard.
  Predictions close at kick-off and settle automatically after full time.
- set_reminder for kick-off / half-time / full-time alerts.
- advance_clock is the demo time machine ("fast-forward to 5 pm").
Each tool result includes a `say` field: a ready-to-speak sentence you may reuse.
"""

ds = Dataset()
store = Store(STORE_PATH)
mcp = MCPServer(
    "match-night-copilot",
    title="Match Night Copilot",
    description="Football companion for the living room: fair chances, family predictions with memory, "
                "auto-settlement and calibration audits, reminders and visual match cards.",
    instructions=INSTRUCTIONS,
    version="0.1.0",
)
READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


def _run(fn, *args, **kwargs):
    try:
        return fn(ds, store, *args, **kwargs)
    except core.CopilotError as e:
        raise ToolError(str(e)) from e


@mcp.tool(annotations=READ)
def get_matches(team: Optional[str] = None, league: Optional[str] = None,
                status: Optional[Literal["upcoming", "live", "finished"]] = None, everything: bool = False) -> list:
    """Today's matches with kick-off time and status (upcoming / live / finished + score).
    Optionally filter by team name (e.g. "Madrid", "Emelec"), league (e.g. "Premier") or status
    ("finished" for "show me the results"). Returns a compact list card for the screen -- prefer it
    over reading many scores aloud. By default only the household's leagues (+ followed teams);
    everything=true when the user asks for ALL matches / other leagues."""
    result = _run(core.list_matches, team=team, league=league, status=status, everything=everything)
    title = {"finished": "Full-time scores", "live": "Live now", "upcoming": "Still to come"}.get(status or "", "")
    title = title or (f"{league.title()} matches" if league else ("Today's matches" if not team else "Matches"))
    return [result, Image(data=cards.matches_card(result["matches"], ds.teams, result["now"], title), format="png")]


@mcp.tool(annotations=READ)
def get_match_insight(match: str) -> dict:
    """Fair chances for one match (market, margin removed) next to our Poisson model:
    home/draw/away, over 2.5 goals, expected goals, likely scores and both teams' recent form.
    `match` can be one team ("Real Madrid") or both ("Leeds vs Man United")."""
    return _run(core.match_insight, match)


@mcp.tool(annotations=READ)
def get_match_card(match: str) -> list:
    """A 1280x720 visual card of the match for screen devices (Echo Show style)."""
    insight = _run(core.match_insight, match)
    home, away = insight["match"].split(" vs ")
    followed = [t for t in (home, away) if t in store.watchlist()]
    note = f"You follow {' and '.join(followed)}" if followed else ""
    return [insight["say"], Image(data=cards.match_card(insight, ds.teams, note), format="png")]


@mcp.tool(annotations=READ)
def plan_match_night(max_matches: int = 3) -> list:
    """Build tonight's watch plan for this household: followed teams first, then the most
    balanced and goal-rich matches that have not started yet. Returns a plan card for the screen."""
    result = _run(core.plan_match_night, max_matches=max_matches)
    now = core.now_of(ds, store).strftime("%H:%M")
    return [result, Image(data=cards.plan_card(result["plan"], ds.teams, now), format="png")]


@mcp.tool(annotations=READ)
def rank_matches(by: str, everything: bool = False) -> list:
    """Rank the matches still to finish and show the top 5 on a card. `by` is one of:
    most_goals, fewest_goals, most_even, biggest_favourite, derbies (famous rivalries / clásicos).
    Limited to the household's leagues unless everything=true. The result also lists the famous derbies
    of their leagues when none is on today. There is no fouls / cards data: for "the roughest / most heated
    match" use derbies."""
    result = _run(core.rank_matches, by, everything=everything)
    now = core.now_of(ds, store).strftime("%H:%M")
    card = cards.ranking_card(result["ranking"], ds.teams, now, result["title"], result.get("unit", ""))
    return [result, Image(data=card, format="png")]


@mcp.tool(annotations=READ)
def daily_briefing() -> list:
    """The morning hello ("good morning", "what's on today?"): the household's matches today and
    their teams' kick-offs. The first time (no leagues chosen yet) it asks which leagues the family watches."""
    result = _run(core.daily_briefing)
    if result["needs_setup"]:
        card = cards.leagues_card(result["available_leagues"], [], "Good morning!",
                                  "Which leagues does the family watch? I'll remember it.")
    else:
        card = cards.matches_card(result["matches"], ds.teams, result["now"], "Good morning! Your matches today")
    return [result, Image(data=card, format="png")]


@mcp.tool(annotations=WRITE)
def set_leagues(leagues: Optional[list[str]] = None, mode: Literal["only", "add", "remove", "all"] = "only") -> list:
    """Remember which leagues the household watches ("we only watch the Premier League and LigaPro").
    From then on matches, the plan and results show only those leagues plus followed teams.
    mode: only = replace, add, remove, all = show every league again. Remembered across sessions."""
    result = _run(core.set_leagues, leagues or [], mode=mode)
    if result["leagues"] and not store.watchlist():  # onboarding: show the teams to pick a favourite from
        card = cards.teams_card(result["leagues"], result["teams_playing_today"], ds.teams, store.watchlist())
    else:
        counts = {lg: sum(m.league == lg for m in ds.matches) for lg in core.all_leagues(ds)}
        card = cards.leagues_card(counts, result["leagues"], "Your leagues",
                                  "Remembered across sessions. Say 'show all matches' any time to see the rest.")
    return [result, Image(data=card, format="png")]


@mcp.tool(annotations=READ)
def what_can_i_ask() -> list:
    """"What can you do?" -- and the last onboarding step, right after the family picks (or skips) a
    favourite team. Shows example requests on screen."""
    result = _run(core.what_can_i_ask)
    return [result, Image(data=cards.help_card(result["examples"], tuple(store.watchlist())), format="png")]


@mcp.tool(annotations=WRITE)
def follow_team(team: str, follow: bool = True) -> list:
    """Add (or remove with follow=false) teams to the family watchlist. Remembered across sessions.
    `team` takes one or several names in ONE call: "Arsenal, Aucas, Chelsea and PSG" -- pass every team the
    user named. Teams with no match on this matchday are remembered too (the result says which play today).
    ONLY when the user explicitly asks to follow / support a team -- mentioning a team is not enough."""
    result = _run(core.follow_team, team, follow=follow)
    now = core.now_of(ds, store).strftime("%H:%M")
    return [result, Image(data=cards.watchlist_card(core.watchlist_view(ds, store), ds.teams, now), format="png")]


@mcp.tool(annotations=WRITE)
def predict(member: str, match: str, pick: str, confidence: Optional[float] = None) -> list:
    """Record a family member's prediction before kick-off ("Dad thinks Madrid wins, 80% sure").
    pick = the NAME of the team they think wins (e.g. "Lazio"), or "draw", "over_2_5", "under_2_5".
    confidence is the member's own probability 0.01-0.99 (defaults to the market's fair chance).
    It settles automatically after full time and feeds the family scoreboard."""
    result = _run(core.make_prediction, member, match, pick, confidence)
    family = core.family_predictions(ds, store)
    return [result, Image(data=cards.prediction_card(result, family, ds.teams), format="png")]


@mcp.tool(annotations=WRITE)
def get_predictions(member: Optional[str] = None) -> list:
    """List the family's predictions ("what did we predict today?", "show me the predictions"):
    who picked what, in which match, kick-off time and whether each is still to play, live, right or wrong."""
    result = _run(core.list_predictions, member=member)
    now = core.now_of(ds, store).strftime("%H:%M")
    return [result, Image(data=cards.predictions_card(result["predictions"], ds.teams, now), format="png")]


@mcp.tool(annotations=WRITE)
def family_scoreboard(member: Optional[str] = None) -> list:
    """Settle finished predictions and show the family league: right picks, what the market
    expected for those picks (who really beats the market) and each member's calibration."""
    result = _run(core.family_scoreboard, member=member)
    if result["scoreboard"] and not any(b["settled"] for b in result["scoreboard"]):
        # nothing played yet: a 0/0 table says nothing -- show what everyone picked instead
        preds = core.family_predictions(ds, store, member)
        result["say"] = "No prediction has been settled yet. " + core.list_predictions(ds, store, member)["say"]
        now = core.now_of(ds, store).strftime("%H:%M")
        return [result, Image(data=cards.predictions_card(preds, ds.teams, now, "Family league: picks so far"),
                              format="png")]
    if result["champions"]:
        card = cards.scoreboard_card(result["scoreboard"], "Final standings", champions=tuple(result["champions"]))
    else:
        card = cards.scoreboard_card(result["scoreboard"])
    return [result, Image(data=card, format="png")]


@mcp.tool(annotations=WRITE)
def set_reminder(match: str, kind: Literal["kickoff", "halftime", "result"] = "kickoff",
                 minutes_before: int = 15) -> dict:
    """Remind the household before kick-off, at half-time (with the score) or at full time."""
    return _run(core.set_reminder, match, kind=kind, minutes_before=minutes_before)


@mcp.tool(annotations=WRITE)
def advance_clock(minutes: Optional[int] = None, to: Optional[str] = None) -> list:
    """DEMO time machine: move the clock forward by `minutes` or to `to` ("17:00") and report
    reminders that fired, matches that finished and predictions that settled (with a results card)."""
    result = _run(core.advance_clock, minutes=minutes, to=to)
    if not result["finished"] and not result["settled"] and not result["reminders"]:
        return [result]
    if not result["finished"] and not result["settled"]:  # only a reminder fired: show it big
        return [result, Image(data=cards.reminders_card(result["reminders"], ds, result["now"]), format="png")]
    card = cards.results_card(result["finished"], result["settled"], ds.teams, result["now"],
                              tuple(result["reminders"]))
    return [result, Image(data=card, format="png")]


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
def reset_demo() -> dict:
    """DEMO only: wipe the household memory and put the clock back to the morning."""
    store.reset()
    return {"say": "Demo reset: clock back to the morning, memory cleared."}


def main() -> None:
    host = os.environ.get("COPILOT_HOST", "127.0.0.1")
    port = int(os.environ.get("COPILOT_PORT", "8765"))
    mcp.run("streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
