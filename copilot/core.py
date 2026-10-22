"""What the assistant can do, independent of the MCP transport.

Every function takes the dataset, the household store and "now" (the demo
clock), and returns plain dicts that read well to an LLM and to a person:
each result carries a short ``say`` sentence written for voice.
"""

from __future__ import annotations

import re

from datetime import datetime, timedelta
from typing import Optional

from fairodds import Forecast, audit

from copilot.data import MATCH_LENGTH, Dataset, Match, _norm
from copilot.model import predict
from copilot.store import Store

PICKS = ("home", "draw", "away", "over_2_5", "under_2_5")
_PICK_TEXT = {"home": "{home} win", "draw": "a draw", "away": "{away} win",
              "over_2_5": "over 2.5 goals", "under_2_5": "under 2.5 goals"}
REMINDER_KINDS = ("kickoff", "halftime", "result")
DISAGREEMENT = 0.07  # model vs market gap worth mentioning


class CopilotError(ValueError):
    """A request the assistant cannot fulfil (unknown match, match already started...)."""


def _pct(p: float) -> str:
    return f"{p * 100:.0f}%"


def spoken_time(dt: datetime) -> str:
    """'2:47 pm' -- how a person says it (voice output), not '14:47'."""
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}" if dt.minute else f"{h} {'am' if dt.hour < 12 else 'pm'}"


def now_of(ds: Dataset, store: Store) -> datetime:
    return store.get_now() or ds.default_now()


def _match(ds: Dataset, query: str) -> Match:
    m = ds.find_match(query)
    if m is None:
        raise CopilotError(f"I couldn't find a match for '{query}' on the demo matchday.")
    return m


def pick_text(m: Match, pick: str) -> str:
    return _PICK_TEXT[pick].format(home=m.home, away=m.away)


def market_probability(m: Match, pick: str) -> float:
    f = m.market_fair
    if pick == "under_2_5":
        return 1 - f["over_2_5"]
    return f[pick]


def pick_won(m: Match, pick: str) -> bool:
    h, a = m.result["home"], m.result["away"]
    return {"home": h > a, "draw": h == a, "away": h < a, "over_2_5": h + a > 2, "under_2_5": h + a < 3}[pick]


def _summary(m: Match, now: datetime) -> dict:
    status = m.status(now)
    out = {"id": m.id, "match": m.label(), "league": m.league, "kickoff": m.kickoff.strftime("%H:%M"),
           "status": status}
    if status == "finished":
        out["score"] = f"{m.result['home']}-{m.result['away']}"
    derby = derby_of(m.home, m.away)
    if derby:
        out["derby"] = derby["name"]
    return out


# --- derbies (clásicos) ----------------------------------------------------------------

# Famous rivalries, each side with the names people (and our data) use. A fact list, not an opinion.
DERBIES = [
    # Ecuador
    ("Clásico del Astillero", "LigaPro Ecuador", ("Barcelona SC",), ("Emelec",)),
    ("Clásico capitalino", "LigaPro Ecuador", ("LDU Quito", "Liga de Quito", "Liga"), ("Aucas",)),
    ("Clásico manabita", "LigaPro Ecuador", ("Delfin SC", "Delfin"), ("Manta FC", "Manta")),
    # England
    ("North London derby", "Premier League", ("Arsenal",), ("Tottenham", "Tottenham Hotspur", "Spurs")),
    ("Merseyside derby", "Premier League", ("Liverpool",), ("Everton",)),
    ("Manchester derby", "Premier League", ("Manchester United", "Man United"), ("Manchester City", "Man City")),
    ("North-West derby", "Premier League", ("Manchester United", "Man United"), ("Liverpool",)),
    ("M23 derby", "Premier League", ("Brighton",), ("Crystal Palace",)),
    ("Roses rivalry", "Premier League", ("Leeds",), ("Manchester United", "Man United")),
    # Spain
    ("El Clásico", "La Liga", ("Real Madrid",), ("Barcelona", "FC Barcelona", "Barca")),
    ("Madrid derby", "La Liga", ("Real Madrid",), ("Atletico Madrid", "Atletico")),
    ("Seville derby", "La Liga", ("Sevilla",), ("Real Betis", "Betis")),
    ("Basque derby", "La Liga", ("Athletic Club", "Athletic Bilbao"), ("Real Sociedad",)),
    # Italy
    ("Derby della Madonnina", "Serie A", ("AC Milan", "Milan"), ("Inter", "Inter Milan", "Internazionale")),
    ("Derby della Capitale", "Serie A", ("Roma", "AS Roma"), ("Lazio",)),
    ("Derby d'Italia", "Serie A", ("Juventus",), ("Inter", "Inter Milan", "Internazionale")),
    ("Derby della Mole", "Serie A", ("Juventus",), ("Torino",)),
    # Germany
    ("Der Klassiker", "Bundesliga", ("Bayern Munich", "Bayern Munchen", "Bayern"), ("Borussia Dortmund", "Dortmund")),
    ("Revierderby", "Bundesliga", ("Borussia Dortmund", "Dortmund"), ("Schalke 04", "Schalke")),
    # France
    ("Le Classique", "Ligue 1", ("Paris Saint Germain", "PSG"), ("Marseille",)),
    ("Derby du Rhône", "Ligue 1", ("Lyon",), ("Saint Etienne",)),
    ("Côte d'Azur derby", "Ligue 1", ("Nice",), ("Monaco",)),
    # Mexico
    ("Clásico Nacional", "Liga MX", ("America", "Club America"), ("Guadalajara", "Chivas")),
    ("Clásico Regio", "Liga MX", ("Monterrey",), ("Tigres", "Tigres UANL")),
    ("Clásico Capitalino", "Liga MX", ("America", "Club America"), ("Pumas", "Pumas UNAM")),
]


def derby_of(home: str, away: str) -> Optional[dict]:
    h, a = _norm(home), _norm(away)
    for name, league, side1, side2 in DERBIES:
        s1, s2 = {_norm(x) for x in side1}, {_norm(x) for x in side2}
        if (h in s1 and a in s2) or (h in s2 and a in s1):
            return {"name": name, "league": league}
    return None


# --- the household's leagues ------------------------------------------------------

LEAGUE_ALIASES = {  # how people say them -> the dataset's league names
    "premier": "Premier League", "english": "Premier League", "epl": "Premier League", "england": "Premier League",
    "la liga": "La Liga", "laliga": "La Liga", "spanish": "La Liga", "spain": "La Liga",
    "serie a": "Serie A", "italian": "Serie A", "italy": "Serie A",
    "ligue 1": "Ligue 1", "french": "Ligue 1", "france": "Ligue 1",
    "bundesliga": "Bundesliga", "german": "Bundesliga", "germany": "Bundesliga",
    "ligapro": "LigaPro Ecuador", "ecuador": "LigaPro Ecuador", "ecuadorian": "LigaPro Ecuador",
    "liga mx": "Liga MX", "mexican": "Liga MX", "mexico": "Liga MX",
    # Spanish
    "inglesa": "Premier League", "inglaterra": "Premier League", "espanola": "La Liga", "española": "La Liga",
    "espana": "La Liga", "españa": "La Liga", "italiana": "Serie A", "italia": "Serie A", "francesa": "Ligue 1",
    "francia": "Ligue 1", "alemana": "Bundesliga", "alemania": "Bundesliga", "ecuatoriana": "LigaPro Ecuador",
    "mexicana": "Liga MX",
}


def all_leagues(ds: Dataset) -> list[str]:
    return sorted({m.league for m in ds.matches})


def resolve_league(ds: Dataset, name: str) -> str:
    q = name.strip().lower()
    for lg in all_leagues(ds):
        if q == lg.lower() or (len(q) >= 4 and q in lg.lower()):
            return lg
    # "la liga inglesa" is the English league: the generic "la liga" is tried last
    for alias, lg in sorted(LEAGUE_ALIASES.items(), key=lambda kv: kv[0] in ("la liga", "laliga")):
        if alias in q:
            return lg
    raise CopilotError(f"I don't have a league called '{name}' today. Leagues on this matchday: "
                       + ", ".join(all_leagues(ds)) + ".")


def is_household_match(m: Match, leagues: list[str], followed: list[str]) -> bool:
    """No leagues chosen = everything; otherwise their leagues plus any team they follow."""
    return not leagues or m.league in leagues or m.home in followed or m.away in followed


def household_matches(ds: Dataset, store: Store) -> list[Match]:
    """Their leagues + followed teams + any match someone in the family made a prediction on
    (Mum's pick on a Liga MX game must show up even if Liga MX isn't one of their leagues)."""
    leagues, followed = store.get_leagues(), store.watchlist()
    predicted = {r["match_id"] for r in store.predictions()}
    return [m for m in ds.matches if m.id in predicted or is_household_match(m, leagues, followed)]


def set_leagues(ds: Dataset, store: Store, leagues: list[str], mode: str = "only") -> dict:
    """mode: only (replace), add, remove, all (clear the filter: every league again)."""
    if mode == "all":
        store.set_leagues([])
        return {"leagues": [], "say": f"Done, you'll see every league again: {len(ds.matches)} matches today."}
    names = [resolve_league(ds, n) for n in leagues]
    current = store.get_leagues()
    new = {"only": names, "add": current + [n for n in names if n not in current],
           "remove": [c for c in current if c not in names]}.get(mode)
    if new is None:
        raise CopilotError("mode must be only, add, remove or all")
    store.set_leagues(new)
    n = len(household_matches(ds, store))
    shown = " and ".join(new) if new else "every league"
    teams = sorted({t for m in ds.matches if m.league in new for t in (m.home, m.away)})
    say = (f"Got it, from now on I'll show {shown}" + (" plus the teams you follow" if store.watchlist() and new else "")
           + f": {n} matches today.")
    if new and not store.watchlist():  # onboarding, step 2: a favourite team
        say += " Does the family have a favourite team? The teams are on screen: tell me one or more, or say none."
    return {"leagues": new, "matches_today": n, "teams_playing_today": teams, "say": say}


EXAMPLES = [
    ("Plan the day", "What should we watch today?"),
    ("Any match", "Tell me about Juventus against Lazio"),
    ("Family game", "Dad thinks Real Madrid wins"),
    ("Who picked what", "What did the family predict?"),
    ("Reminders", "Remind us at half-time of the Emelec game"),
    ("Time machine (demo)", "Fast-forward to 5 pm"),
]


def what_can_i_ask(ds: Dataset, store: Store) -> dict:
    """Onboarding, last step (and "what can you do?"): example requests."""
    followed = store.watchlist()
    playing = {t for m in ds.matches for t in (m.home, m.away)}
    star = next((t for t in followed if t in playing), None)
    examples = [(k, v.replace("Emelec", star) if star else v) for k, v in EXAMPLES]
    return {"examples": [{"what": k, "say_this": v} for k, v in examples],
            "say": ("You're all set" + (f", and the family now follows {_and(followed)}" if followed else "")
                    + "! You can ask me what to watch today, about any match, or start a family "
                    "prediction like 'Dad thinks Real Madrid wins'. A few more ideas are on screen.")}


def daily_briefing(ds: Dataset, store: Store) -> dict:
    """The morning hello: today's games for this household, or -- first time -- which leagues they watch."""
    now = now_of(ds, store)
    leagues, followed = store.get_leagues(), store.watchlist()
    if not leagues and not followed:
        counts = {lg: sum(m.league == lg for m in ds.matches) for lg in all_leagues(ds)}
        return {"now": now.strftime("%H:%M"), "needs_setup": True, "available_leagues": counts,
                "say": ("Good morning! I'm your Match Night Copilot: I plan what to watch, follow your teams "
                        f"and run a family prediction game. There are {len(ds.matches)} matches today across "
                        f"{len(counts)} leagues. Which ones does the family watch? I'll remember it.")}
    mine = [m for m in household_matches(ds, store) if m.status(now) != "finished"]
    mine.sort(key=lambda m: m.kickoff)
    items = [_summary(m, now) for m in mine]
    team_games = [m for m in mine if m.home in followed or m.away in followed]
    parts = [f"Good morning! Today you have {len(items)} match{'es' if len(items) != 1 else ''}"
             + (f" in {' and '.join(leagues)}" if leagues else "")]
    for m in team_games[:2]:
        t = m.home if m.home in followed else m.away
        parts.append(f"{t} play at {spoken_time(m.kickoff)}")
    if items:
        parts.append(f"first up {mine[0].label()} at {spoken_time(mine[0].kickoff)}")
    say = ", ".join(parts) + ". Want the plan for today?"
    if not items:
        say = "Good morning! Nothing left today in your leagues. Want to see everything else?"
    return {"now": now.strftime("%H:%M"), "needs_setup": False, "leagues": leagues, "following": followed,
            "matches": items, "say": say}


# --- reading -----------------------------------------------------------------

def _kickoff(ds: Dataset, item: dict) -> datetime:
    return ds.find_match(item["id"]).kickoff


def list_matches(ds: Dataset, store: Store, team: Optional[str] = None, league: Optional[str] = None,
                 status: Optional[str] = None, everything: bool = False) -> dict:
    now = now_of(ds, store)
    ms = ds.matches
    hidden = 0
    if not (team or league or everything):  # the household's own leagues unless asked for more
        mine = household_matches(ds, store)
        hidden = len(ms) - len(mine)
        ms = mine
    if status:
        ms = [m for m in ms if m.status(now) == status]
    if team:
        t = ds.find_team(team)
        if t is None:
            raise CopilotError(f"I don't know a team called '{team}' on this matchday.")
        ms = [m for m in ms if t in (m.home, m.away)]
    if league:
        ms = [m for m in ms if league.lower() in m.league.lower()]
    items = [_summary(m, now) for m in ms]
    upcoming = [i for i in items if i["status"] == "upcoming"]
    say = (f"There are {len(items)} matches" + (f", {len(upcoming)} still to start" if upcoming else "")
           + (f". Next up: {upcoming[0]['match']} at {spoken_time(_kickoff(ds, upcoming[0]))}." if upcoming else "."))
    if hidden:
        say += f" ({hidden} more in other leagues -- just ask for all matches.)"
    return {"now": now.strftime("%H:%M"), "matches": items, "hidden_other_leagues": hidden, "say": say}


def match_insight(ds: Dataset, store: Store, query: str) -> dict:
    m = _match(ds, query)
    now = now_of(ds, store)
    p = predict(ds.league_ratings(m.league_id), m.home, m.away)
    f = m.market_fair
    favourite = max(("home", "draw", "away"), key=lambda k: f[k])
    model = {"home": p.home, "draw": p.draw, "away": p.away}
    gaps = {k: model[k] - f[k] for k in model}
    biggest = max(gaps, key=lambda k: abs(gaps[k]))
    form = {t: _form(ds, t) for t in (m.home, m.away)}

    derby = derby_of(m.home, m.away)
    say = ((f"It's a derby: the {derby['name']}! " if derby else "")
           + f"The market makes it {pick_text(m, favourite)} at {_pct(f[favourite])}"
           + (f"; draw {_pct(f['draw'])}" if favourite != "draw" else "")
           + f". Expected goals {p.xg_home} to {p.xg_away}, over 2.5 goals {_pct(f.get('over_2_5', p.over_2_5))}.")
    if abs(gaps[biggest]) >= DISAGREEMENT:
        say += (f" Our model is {'more' if gaps[biggest] > 0 else 'less'} keen on {pick_text(m, biggest)} "
                f"({_pct(model[biggest])}) -- but the market is usually the sharper of the two.")
    out = {
        **_summary(m, now), "venue": m.venue,
        "market_fair_probability": {k: round(v, 3) for k, v in f.items()},
        "model": {"home": round(p.home, 3), "draw": round(p.draw, 3), "away": round(p.away, 3),
                  "over_2_5": round(p.over_2_5, 3), "both_teams_score": round(p.btts, 3),
                  "expected_goals": [p.xg_home, p.xg_away],
                  "most_likely_scores": [{"score": s, "probability": round(q, 3)} for s, q in p.top_scores]},
        "recent_form": form,
        "say": say,
    }
    return out


def _form(ds: Dataset, team: str) -> dict:
    recent = ds.teams[team]["recent"]
    letters = "".join("W" if r["gf"] > r["gc"] else "D" if r["gf"] == r["gc"] else "L" for r in recent)
    xgs = [r["xg"] for r in recent if r.get("xg") is not None]
    return {"last_5": letters, "goals_for": sum(r["gf"] for r in recent), "goals_against": sum(r["gc"] for r in recent),
            "avg_xg": round(sum(xgs) / len(xgs), 2) if xgs else None}


def plan_match_night(ds: Dataset, store: Store, max_matches: int = 3) -> dict:
    """Agentic helper: pick tonight's must-watch matches for this household --
    followed teams first, then the most balanced and goal-rich games still to start."""
    now = now_of(ds, store)
    followed = set(store.watchlist())
    scored = []
    for m in household_matches(ds, store):
        if m.status(now) != "upcoming":
            continue
        f = m.market_fair
        balance = 1 - abs(f["home"] - f["away"])
        goals = f.get("over_2_5", 0.5)
        follows = [t for t in (m.home, m.away) if t in followed]
        score = (10 if follows else 0) + balance + goals
        derby = derby_of(m.home, m.away)
        score += 0.6 if derby else 0
        reasons = ([f"you follow {' and '.join(follows)}"] if follows else []) + ([derby["name"]] if derby else []) \
            + (["evenly matched"] if balance > 0.85 else []) + (["goals expected"] if goals > 0.58 else [])
        scored.append((score, m, reasons or ["a solid game"]))
    scored.sort(key=lambda s: -s[0])
    chosen = sorted(scored[:max_matches], key=lambda s: s[1].kickoff)  # best ones, shown in kick-off order
    picks = [{**_summary(m, now), "why": ", ".join(r)} for _, m, r in chosen]
    if not picks:
        return {"plan": [], "say": "Nothing left to start on this matchday."}
    say = "Today's plan: " + "; then ".join(
        f"{p['match']} at {spoken_time(m.kickoff)} ({p['why']})" for p, (_, m, _r) in zip(picks, chosen)) + "."
    return {"plan": picks, "say": say}


RANKINGS = {  # by -> (title, what the number means)
    "most_goals": ("Most goals expected", "chance of 3+ goals"),
    "fewest_goals": ("Fewest goals expected", "chance of 2 goals or fewer"),
    "most_even": ("Most even matches", "home vs away chance"),
    "biggest_favourite": ("Biggest favourites", "chance to win"),
    "derbies": ("Derbies today", "rivalry"),
}


def rank_matches(ds: Dataset, store: Store, by: str, everything: bool = False, limit: int = 5) -> dict:
    """Matches still to finish, ranked: most / fewest goals expected, most even, biggest favourite, or derbies.
    Uses the market's fair chances (the model's expected goals are shown alongside)."""
    by = by.strip().lower().replace(" ", "_").replace("-", "_")
    by = {"goals": "most_goals", "most_goal": "most_goals", "least_goals": "fewest_goals", "fewer_goals": "fewest_goals",
          "even": "most_even", "closest": "most_even", "balanced": "most_even", "favourite": "biggest_favourite",
          "favorite": "biggest_favourite", "biggest_favorite": "biggest_favourite", "derby": "derbies",
          "classics": "derbies", "clasicos": "derbies", "rivalries": "derbies"}.get(by, by)
    if by not in RANKINGS:
        raise CopilotError("by must be one of: " + ", ".join(RANKINGS))
    now = now_of(ds, store)
    pool = ds.matches if everything else household_matches(ds, store)
    left = [m for m in pool if m.status(now) != "finished"]
    rows = []
    for m in left:
        f = m.market_fair
        over = f.get("over_2_5")
        if over is None:
            over = predict(ds.league_ratings(m.league_id), m.home, m.away).over_2_5
        p = predict(ds.league_ratings(m.league_id), m.home, m.away)
        fav = "home" if f["home"] >= f["away"] else "away"
        derby = derby_of(m.home, m.away)
        if by == "most_goals":
            key, value, shown = over, over, _pct(over)
        elif by == "fewest_goals":
            key, value, shown = 1 - over, 1 - over, _pct(1 - over)
        elif by == "most_even":
            key, value, shown = 1 - abs(f["home"] - f["away"]), None, f"{f['home'] * 100:.0f}% – {f['away'] * 100:.0f}%"
        elif by == "biggest_favourite":
            key, value, shown = f[fav], f[fav], _pct(f[fav])
        else:
            if not derby:
                continue
            key, value, shown = -m.kickoff.timestamp(), None, derby["name"]
        xg = round(p.xg_home + p.xg_away, 1)
        note = {"most_goals": f"model: {xg} goals", "fewest_goals": f"model: {xg} goals",
                "biggest_favourite": f"{m.home if fav == 'home' else m.away} to win", "most_even": "home – away",
                }.get(by, "")
        rows.append((key, m, {**_summary(m, now), "value": shown, "bar": value, "note": note,
                              "expected_goals": round(p.xg_home + p.xg_away, 1),
                              "favourite": m.home if fav == "home" else m.away}))
    rows.sort(key=lambda r: -r[0])
    ranked = [r[2] for r in rows[:limit]]
    title, unit = RANKINGS[by]
    hidden = 0 if everything else sum(1 for m in ds.matches if m.status(now) != "finished") - len(left)
    if not ranked:
        say = ("No derby on this matchday" if by == "derbies" else "No matches left to rank on this matchday") + (
            " in your leagues -- want me to look at every league?" if hidden else ".")
        famous = [n for n, lg, *_ in DERBIES if not store.get_leagues() or lg in store.get_leagues()]
        return {"by": by, "title": title, "ranking": [], "famous_derbies": famous, "hidden_other_leagues": hidden,
                "say": say}
    top, rest = ranked[0], ranked[1:3]
    m0 = next(r[1] for r in rows if r[2] is top)
    if by == "derbies":
        say = (f"Today's derb{'y' if len(ranked) == 1 else 'ies'}: the {top['derby']}, {top['match']} at "
               f"{spoken_time(m0.kickoff)}" + "".join(f"; the {r['derby']}, {r['match']}" for r in ranked[1:]) + ".")
    else:
        detail = {"most_goals": f"{top['value']} chance of three or more goals",
                  "fewest_goals": f"{top['value']} chance of two goals or fewer",
                  "most_even": f"{top['value'].replace(' – ', ' to ')} for home and away",
                  "biggest_favourite": f"{top['favourite']} at {top['value']} to win"}[by]
        say = f"{title}: {top['match']} at {spoken_time(m0.kickoff)}, {detail}" + (
            f". Then {_and([r['match'] for r in rest])}" if rest else "") + "."
    say += " Want the full card of the first one?"
    return {"by": by, "title": title, "unit": unit, "ranking": ranked, "hidden_other_leagues": hidden, "say": say}


# --- household memory ----------------------------------------------------------

_TEAM_SPLIT = re.compile(r"\s*(?:,|&|\+|/|\band\b|\by\b)\s*", re.I)
_SMALL_WORDS = {"de", "del", "la", "el", "los", "las", "of", "the", "y", "and"}


def _and(items: list[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _clean_team_name(raw: str) -> str:
    """A team that isn't in today's data, as the family said it: tidy capitals ("psg" -> "PSG", "aucas" -> "Aucas")."""
    words = re.sub(r"^(el|la|los|las|the)\s+", "", raw.strip(" .!?¡¿\"'"), flags=re.I).split()
    out = []
    for i, w in enumerate(words):
        if w.islower():
            w = w if (i and w in _SMALL_WORDS) else (w.upper() if len(w) <= 3 and w not in _SMALL_WORDS else w.capitalize())
        out.append(w)
    return " ".join(out)


def follow_team(ds: Dataset, store: Store, team: str, follow: bool = True) -> dict:
    """One or several teams ("Arsenal, Aucas, Chelsea and PSG"). A team that doesn't play on this matchday
    is still remembered: the family follows it, it just has no match today."""
    names = [n for n in _TEAM_SPLIT.split(team) if n and n.strip(" .!?")]
    if not names:
        raise CopilotError("Say which team to follow.")
    now = now_of(ds, store)
    playing = {t for m in ds.matches for t in (m.home, m.away)}
    done, unchanged = [], []
    for raw in names:
        t = ds.find_team(raw)
        if not follow:  # unfollow: also teams remembered by name only
            t = t or next((w for w in store.watchlist() if w.lower() == _clean_team_name(raw).lower()), None)
            (done if t and store.unwatch(t) else unchanged).append(t or _clean_team_name(raw))
            continue
        t = t or _clean_team_name(raw)
        if len(t) < 2 or len(t) > 40:
            raise CopilotError(f"'{raw}' doesn't look like a team name.")
        (done if store.watch(t, now) else unchanged).append(t)
    teams = done + unchanged
    today = [t for t in teams if t in playing]
    off = [t for t in teams if t not in playing]
    if not follow:
        say = (f"Done, the family no longer follows {_and(done)}." if done
               else f"The family wasn't following {_and(unchanged)}.")
    else:
        say = f"Done, the family follows {_and(teams)}." if done else f"The family already follows {_and(teams)}."
        if off:
            verb = "plays" if len(today) == 1 else "play"
            say += ((f" {_and(today)} {verb} today; " if today else " ")
                    + f"{_and(off)} {'has' if len(off) == 1 else 'have'} no match on this matchday, "
                    + "but I'll remember " + ("it." if len(off) == 1 else "them."))
    return {"team": teams[0], "teams": teams, "changed": bool(done), "playing_today": today,
            "not_playing_today": off, "watchlist": store.watchlist(), "say": say}


def resolve_pick(ds: Dataset, m: Match, pick: str) -> str:
    """A pick by TEAM NAME ("Lazio"), or draw / over_2_5 / under_2_5 (home / away also accepted).
    Naming the team avoids home/away mix-ups when the match is said in reverse order."""
    p = pick.strip().lower().replace(" ", "_").replace(".", "_")
    aliases = {"tie": "draw", "empate": "draw", "over": "over_2_5", "over_2_5_goals": "over_2_5",
               "under": "under_2_5", "under_2_5_goals": "under_2_5"}
    p = aliases.get(p, p)
    if p in PICKS:
        return p
    team = ds.find_team(pick)
    if team == m.home:
        return "home"
    if team == m.away:
        return "away"
    raise CopilotError(f"'{pick}' is not a team in {m.label()} -- say a team name, draw, over_2_5 or under_2_5.")


def make_prediction(ds: Dataset, store: Store, member: str, match: str, pick: str,
                    confidence: Optional[float] = None) -> dict:
    m = _match(ds, match)
    now = now_of(ds, store)
    pick = resolve_pick(ds, m, pick)
    if m.status(now) != "upcoming":
        raise CopilotError(f"{m.label()} has already started -- predictions close at kick-off.")
    market = market_probability(m, pick)
    stated = confidence is not None
    conf = confidence if stated else market  # unstated: the audit uses the market's chance
    if not 0.01 <= conf <= 0.99:
        raise CopilotError("confidence must be between 1% and 99%")
    member = member.strip().title()
    store.add_prediction(member, m.id, pick, conf, market, now)
    return {"member": member, "match": m.label(), "pick": pick_text(m, pick), "confidence": round(conf, 2),
            "market_probability": round(market, 3),
            "confidence_stated": stated,
            "standing": standing_of(ds, store, member, market),
            "say": (f"Saved: {member} says {pick_text(m, pick)}"
                    + (f", {_pct(conf)} sure" if stated else "")
                    + f". The market gives that {_pct(market)}. I'll settle it after the final whistle.")}


def standing_of(ds: Dataset, store: Store, member: str, market: float) -> dict:
    """Where this member stands in the family league right now, so the host can add one playful,
    TRUE line after a prediction (defending the title, chasing the leader, a bold underdog call...)
    without another tool call."""
    board = family_scoreboard(ds, store)["scoreboard"]
    kind = "underdog call" if market < 0.30 else ("safe pick" if market > 0.70 else "balanced pick")
    played = [b for b in board if b["settled"]]
    if not played:
        others = sorted({b["member"] for b in board} - {member})
        return {"pick_type": kind, "league_started": False, "other_members_with_predictions": others}
    rank = next((i + 1 for i, b in enumerate(board) if b["member"] == member), None)
    leader = board[0]
    out = {"pick_type": kind, "league_started": True, "leader": leader["member"],
           "leader_beat_market_by": leader["picks_above_market_expectation"], "members": len(board)}
    if rank is not None and any(b["member"] == member and b["settled"] for b in board):
        out.update({"rank": rank, "is_leader": rank == 1})
    else:
        out["first_settled_pick_still_to_come"] = True
    return out


def settle_predictions(ds: Dataset, store: Store) -> list[dict]:
    now = now_of(ds, store)
    settled = []
    for row in store.predictions():
        if row["outcome"] is not None:
            continue
        m = ds.find_match(row["match_id"])
        if m is not None and m.status(now) == "finished":
            won = pick_won(m, row["pick"])
            store.settle(row["id"], won)
            settled.append({"member": row["member"], "match": m.label(), "pick": pick_text(m, row["pick"]),
                            "score": f"{m.result['home']}-{m.result['away']}", "correct": won})
    return settled


def family_scoreboard(ds: Dataset, store: Store, member: Optional[str] = None) -> dict:
    """Settles what can be settled, then audits each member: hit rate vs their own
    confidence (calibration) and vs what the market expected (skill)."""
    newly = settle_predictions(ds, store)
    rows = store.predictions(member)
    by_member: dict[str, list] = {}
    for r in rows:
        by_member.setdefault(r["member"], []).append(r)
    board = []
    for name, rs in by_member.items():
        own = audit(Forecast(r["confidence"], None if r["outcome"] is None else bool(r["outcome"])) for r in rs)
        vs_market = audit(Forecast(r["market_probability"], None if r["outcome"] is None else bool(r["outcome"]))
                          for r in rs)
        board.append({
            "member": name, "settled": own.n, "pending": own.voids, "correct": own.hits,
            "expected_by_market": round(vs_market.expected_hits, 2),
            "picks_above_market_expectation": round(own.hits - vs_market.expected_hits, 2),
            "calibration": ("well calibrated" if abs(own.z_score) < 2 else
                            "overconfident" if own.z_score < 0 else "underconfident") if own.n else "no results yet",
            "brier": round(own.brier, 3) if own.n else None,
        })
    board.sort(key=lambda b: (-b["picks_above_market_expectation"], -b["correct"]))
    complete = matchday_complete(ds, store) and not any(b["pending"] for b in board)
    champions = []
    if complete and board and board[0]["settled"]:
        key = (board[0]["picks_above_market_expectation"], board[0]["correct"])
        champions = [b["member"] for b in board if (b["picks_above_market_expectation"], b["correct"]) == key]
    if not board:
        say = "No family predictions yet. Try: 'Dad thinks Real Madrid wins'."
    else:
        top = board[0]
        say = (f"{top['member']} leads: {top['correct']} right out of {top['settled']}, "
               f"{top['picks_above_market_expectation']:+.1f} correct picks more than the market expected "
               f"(a count of picks, not a percentage).")
        if newly:
            say = f"{len(newly)} prediction(s) just settled. " + say
        if champions:
            say = (f"Final standings: {' and '.join(champions)} "
                   f"{'are the family champions' if len(champions) > 1 else 'is the family champion'}! " + say)
    return {"just_settled": newly, "scoreboard": board, "final": complete, "champions": champions, "say": say}


def matchday_complete(ds: Dataset, store: Store) -> bool:
    now = now_of(ds, store)
    return all(m.status(now) == "finished" for m in ds.matches)


def set_reminder(ds: Dataset, store: Store, match: str, kind: str = "kickoff", minutes_before: int = 15) -> dict:
    m = _match(ds, match)
    if kind not in REMINDER_KINDS:
        raise CopilotError(f"kind must be one of {', '.join(REMINDER_KINDS)}")
    at = {"kickoff": m.kickoff - timedelta(minutes=minutes_before),
          "halftime": m.kickoff + timedelta(minutes=47),
          "result": m.kickoff + MATCH_LENGTH}[kind]
    note = {"kickoff": f"{m.label()} kicks off in {minutes_before} minutes",
            "halftime": f"Half-time in {m.label()}", "result": f"Full time in {m.label()}"}[kind]
    store.add_reminder(m.id, at, note)
    return {"match": m.label(), "kind": kind, "at": at.strftime("%H:%M"),
            "say": f"OK, I'll remind you at {spoken_time(at)}: {note[0].lower() + note[1:]}."}


def _reminder_text(ds: Dataset, row) -> str:
    m = ds.find_match(row["match_id"])
    if m is not None and "Half-time" in row["note"] and m.result:
        return f"{row['note']}: {m.result['ht_home']}-{m.result['ht_away']}"
    if m is not None and "Full time" in row["note"] and m.result:
        return f"{row['note']}: {m.result['home']}-{m.result['away']}"
    return row["note"]


def advance_clock(ds: Dataset, store: Store, minutes: Optional[int] = None, to: Optional[str] = None) -> dict:
    """Demo control: move the clock forward ("fast-forward to 16:00") and report
    everything that happened: reminders due, matches finished, predictions settled."""
    now = now_of(ds, store)
    if to:
        hh, mm = (int(x) for x in to.split(":"))
        if hh >= 24 or (hh < 6 and hh < now.hour):  # "midnight" / "1 am": the end of this matchday
            hh, mm = 23, 59
        new = now.replace(hour=hh, minute=mm)
    else:
        new = now + timedelta(minutes=minutes or 60)
    if new < now:
        raise CopilotError("The demo clock only moves forward (use reset_demo to start over).")
    store.set_now(new)
    ours = {m.id for m in household_matches(ds, store)}
    all_finished = [m for m in ds.matches if m.status(now) != "finished" and m.status(new) == "finished"]
    finished = [_summary(m, new) for m in all_finished if m.id in ours]
    others = len(all_finished) - len(finished)
    reminders = [_reminder_text(ds, r) for r in store.due_reminders(new)]
    settled = settle_predictions(ds, store)
    # The household's matches first: predicted ones and followed teams, then the rest by kick-off.
    mine = {s["match"] for s in settled} | {m.label() for m in ds.matches
                                             if {m.home, m.away} & set(store.watchlist())}
    finished.sort(key=lambda f: (f["match"] not in mine, f["kickoff"]))
    parts = [f"It's now {spoken_time(new)}."]
    parts += [r if r.endswith(".") else r + "." for r in reminders]
    if finished:
        parts.append("Full time: " + "; ".join(f"{f['match']} {f['score']}" for f in finished[:4])
                     + (f" and {len(finished) - 4} more" if len(finished) > 4 else "") + ".")
    if others:
        parts.append(f"({others} more finished in other leagues.)")
    if settled:
        parts.append(f"{len(settled)} family prediction(s) settled.")
    elif finished:
        parts.append("No family prediction was on these matches.")
    complete = matchday_complete(ds, store)
    if complete and all_finished and store.predictions():
        parts.append("That was the last match of the day. Want to see who won the family league?")
    # Only these members may be mentioned: a prediction the tool rejected earlier does not exist.
    return {"now": new.strftime("%H:%M"), "reminders": reminders, "finished": finished, "settled": settled,
            "members_with_settled_predictions": sorted({s["member"] for s in settled}),
            "matchday_complete": complete, "finished_in_other_leagues": others,
            "say": " ".join(parts)}


def family_predictions(ds: Dataset, store: Store, member: Optional[str] = None) -> list[dict]:
    """Every saved prediction (only what the store holds -- rejected ones never got here),
    with the match, its kick-off and where it stands now."""
    settle_predictions(ds, store)
    now = now_of(ds, store)
    out = []
    for row in store.predictions(member):
        m = ds.find_match(row["match_id"])
        state = "pending" if row["outcome"] is None else ("right" if row["outcome"] else "wrong")
        out.append({"member": row["member"], "match": m.label(), "league": m.league, "pick": pick_text(m, row["pick"]),
                    "kickoff": m.kickoff.strftime("%H:%M"), "match_status": m.status(now), "state": state,
                    **({"score": f"{m.result['home']}-{m.result['away']}"} if m.status(now) == "finished" else {})})
    out.sort(key=lambda p: (p["kickoff"], p["member"]))
    return out


def list_predictions(ds: Dataset, store: Store, member: Optional[str] = None) -> dict:
    preds = family_predictions(ds, store, member)
    if not preds:
        return {"predictions": [], "say": "No family predictions yet. Try: 'Dad thinks Real Madrid wins'."}
    pending = [p for p in preds if p["state"] == "pending"]
    right = sum(p["state"] == "right" for p in preds)
    say = (f"{len(preds)} prediction{'s' if len(preds) != 1 else ''}: "
           + "; ".join(f"{p['member']} picked {p['pick']} in {p['match']}" for p in preds[:4])
           + (f" and {len(preds) - 4} more" if len(preds) > 4 else "") + ". "
           + (f"{right} right so far, {len(pending)} still to play." if len(pending) < len(preds)
              else "None has been played yet."))
    return {"predictions": preds, "say": say}


def watchlist_view(ds: Dataset, store: Store) -> list[dict]:
    """Followed teams with their match of the day (for the screen)."""
    now = now_of(ds, store)
    out = []
    for t in store.watchlist():
        m = next((m for m in ds.matches if t in (m.home, m.away)), None)
        out.append({"team": t, **({"game": _summary(m, now)} if m else {})})
    return out
