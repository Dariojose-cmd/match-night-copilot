"""Demo matchday: matches, teams and league ratings, plus a demo clock.

The demo replays a real Saturday of football (``data/demo_dataset.json``). A
movable *demo clock* decides what the assistant "knows": before kick-off a
match is upcoming, during it is live, and only ~2 h after kick-off its final
score becomes visible -- so family predictions can be made, then settle on
their own, exactly as they would in real time.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

DATASET = Path(__file__).resolve().parent.parent / "data" / "demo_dataset.json"
MATCH_LENGTH = timedelta(minutes=115)  # 90' + half-time + stoppage: when the result becomes known


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(text.replace("-", " ").replace(".", " ").split())


@dataclass(frozen=True)
class Match:
    id: str
    league_id: str
    league: str
    kickoff: datetime
    home: str
    away: str
    venue: Optional[str]
    market_fair: dict
    result: Optional[dict]

    def status(self, now: datetime) -> str:
        if now < self.kickoff:
            return "upcoming"
        if now < self.kickoff + MATCH_LENGTH:
            return "live"
        return "finished" if self.result is not None else "awaiting result"

    def label(self) -> str:
        return f"{self.home} vs {self.away}"


class Dataset:
    def __init__(self, path: Path = DATASET):
        raw = json.loads(Path(path).read_text())
        self.demo_date: str = raw["demo_date"]
        self.leagues: dict = raw["leagues"]
        self.teams: dict = raw["teams"]
        self.matches: list[Match] = [
            Match(m["id"], m["league_id"], m["league"], datetime.fromisoformat(m["kickoff"]), m["home"], m["away"],
                  m.get("venue"), m["market_fair"], m.get("result"))
            for m in raw["matches"]
        ]
        self._by_id = {m.id: m for m in self.matches}

    def default_now(self) -> datetime:
        """Demo starts at 07:30 local time on the demo day (before the first big kick-offs)."""
        first = min(m.kickoff for m in self.matches)
        return first.replace(hour=7, minute=30, second=0, microsecond=0)

    def find_team(self, query: str) -> Optional[str]:
        q = _norm(query)
        names = list(self.teams)
        for name in names:  # exact, then substring either way, then short code
            if _norm(name) == q:
                return name
        for name in names:
            n = _norm(name)
            if q and (q in n or n in q):
                return name
        for name in names:
            if self.teams[name]["short"].lower() == q:
                return name
        return None

    def find_match(self, query: str) -> Optional[Match]:
        """By id, by one team name ("Madrid"), or by both ("Leeds vs Man United")."""
        if query in self._by_id:
            return self._by_id[query]
        parts = [p for p in _norm(query).replace(" versus ", " vs ").replace(" v ", " vs ").split(" vs ") if p]
        teams = [self.find_team(p) for p in parts]
        teams = [t for t in teams if t]
        for m in self.matches:
            if teams and all(t in (m.home, m.away) for t in teams):
                return m
        return None

    def league_ratings(self, league_id: str) -> dict:
        return self.leagues[league_id]
