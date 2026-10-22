"""Render every screen card of a scripted demo day into docs/screenshots/ (for the README).

Run:  python -m scripts.render_screenshots
Uses a throwaway household database: the demo's real memory is not touched.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from copilot import cards, core
from copilot.data import Dataset
from copilot.store import Store

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = Dataset()
    st = Store(Path(tempfile.mkdtemp()) / "household.db")
    shots: dict[str, bytes] = {}

    counts = {lg: sum(m.league == lg for m in ds.matches) for lg in core.all_leagues(ds)}
    shots["01_good_morning_leagues"] = cards.leagues_card(counts, [], "Good morning!",
                                                          "Which leagues does the family watch? I'll remember it.")
    lg = core.set_leagues(ds, st, ["Premier League", "LigaPro"])
    shots["02_pick_a_team"] = cards.teams_card(lg["leagues"], lg["teams_playing_today"], ds.teams, [])
    core.follow_team(ds, st, "Emelec")
    shots["03_things_you_can_ask"] = cards.help_card(core.what_can_i_ask(ds, st)["examples"], ("Emelec",))
    now = core.now_of(ds, store=st).strftime("%H:%M")
    shots["04_plan"] = cards.plan_card(core.plan_match_night(ds, st)["plan"], ds.teams, now)
    insight = core.match_insight(ds, st, "Leones del Norte vs Emelec")
    shots["05_match_card"] = cards.match_card(insight, ds.teams, "You follow Emelec")
    core.make_prediction(ds, st, "Dad", "Real Madrid", "Real Madrid", 0.8)
    saved = core.make_prediction(ds, st, "Maria", "Juventus", "Lazio")
    shots["06_prediction_saved"] = cards.prediction_card(saved, core.family_predictions(ds, st), ds.teams)
    core.make_prediction(ds, st, "Leo", "Leeds", "draw")
    core.set_reminder(ds, st, "Emelec", "halftime")
    shots["07_family_predictions"] = cards.predictions_card(core.family_predictions(ds, st), ds.teams, now)
    core.advance_clock(ds, st, to="14:45")
    rem = core.advance_clock(ds, st, minutes=2)
    shots["08_halftime_reminder"] = cards.reminders_card(rem["reminders"], ds, rem["now"])
    res = core.advance_clock(ds, st, to="17:00")
    shots["09_results"] = cards.results_card(res["finished"], res["settled"], ds.teams, res["now"],
                                             tuple(res["reminders"]))
    core.make_prediction(ds, st, "Dad", "Monterrey", "draw")
    core.advance_clock(ds, st, to="23:59")
    board = core.family_scoreboard(ds, st)
    shots["10_champion"] = cards.scoreboard_card(board["scoreboard"], "Final standings", tuple(board["champions"]))

    # rankings and the watchlist, on a fresh morning (every league, nothing finished yet)
    st2 = Store(Path(tempfile.mkdtemp()) / "household.db")
    for key, by in (("11_most_goals", "most_goals"), ("12_derbies", "derbies")):
        r = core.rank_matches(ds, st2, by)
        shots[key] = cards.ranking_card(r["ranking"], ds.teams, "07:30", r["title"], r.get("unit", ""))
    core.follow_team(ds, st2, "Emelec, Arsenal, Aucas and PSG")
    shots["13_teams_you_follow"] = cards.watchlist_card(core.watchlist_view(ds, st2), ds.teams, "07:30")

    for name, png in shots.items():
        (OUT / f"{name}.png").write_bytes(png)
        print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
