import asyncio
import json
from datetime import datetime, timedelta

import pytest
from mcp import Client

from copilot import core
from copilot.data import Dataset
from copilot.model import predict
from copilot.store import Store


@pytest.fixture
def env(tmp_path):
    return Dataset(), Store(tmp_path / "household.db")


class TestData:
    def test_demo_matchday_loads(self, env):
        ds, _ = env
        assert len(ds.matches) >= 20 and ds.demo_date == "2026-10-18"
        for m in ds.matches:
            f = m.market_fair
            assert f["home"] + f["draw"] + f["away"] == pytest.approx(1.0, abs=0.01)

    @pytest.mark.parametrize("query,expected", [
        ("Real Madrid", "Real Madrid vs Sevilla"), ("madrid", "Real Madrid vs Sevilla"),
        ("Lazio vs Juventus", "Juventus vs Lazio"), ("Leeds v Manchester United", "Leeds vs Manchester United"),
        ("Emelec", "Leones del Norte vs Emelec"),
    ])
    def test_find_match_by_names_in_any_order(self, env, query, expected):
        assert env[0].find_match(query).label() == expected

    def test_status_follows_the_clock(self, env):
        m = env[0].find_match("Real Madrid")
        assert m.status(m.kickoff - timedelta(minutes=1)) == "upcoming"
        assert m.status(m.kickoff + timedelta(minutes=60)) == "live"
        assert m.status(m.kickoff + timedelta(hours=3)) == "finished"


class TestModel:
    def test_probabilities_are_consistent(self, env):
        ds, _ = env
        m = ds.find_match("Real Madrid")
        p = predict(ds.league_ratings(m.league_id), m.home, m.away)
        assert p.home + p.draw + p.away == pytest.approx(1.0)
        assert 0 < p.over_2_5 < 1 and 0 < p.btts < 1
        assert p.home > p.away  # a strong home side
        assert len(p.top_scores) == 3


class TestFamilyPredictions:
    def test_pick_by_team_name_is_order_independent(self, env):
        ds, st = env
        r = core.make_prediction(ds, st, "maria", "Lazio vs Juventus", "Lazio")
        assert r["pick"] == "Lazio win"  # Juventus is the home side: no home/away mix-up
        assert st.predictions("Maria")[0]["pick"] == "away"

    def test_unknown_pick_is_rejected(self, env):
        with pytest.raises(core.CopilotError):
            core.make_prediction(*env, "dad", "Real Madrid", "Barcelona")

    def test_predictions_close_at_kickoff(self, env):
        ds, st = env
        core.advance_clock(ds, st, to="14:05")
        with pytest.raises(core.CopilotError, match="already started"):
            core.make_prediction(ds, st, "dad", "Real Madrid", "Real Madrid")

    def test_settle_and_scoreboard(self, env):
        ds, st = env
        core.make_prediction(ds, st, "dad", "Real Madrid", "Real Madrid", 0.8)    # 4-1: right
        core.make_prediction(ds, st, "maria", "Juventus", "Lazio")               # 0-3: right, market ~18 %
        core.make_prediction(ds, st, "leo", "Leeds", "draw")                     # 1-1: right
        core.make_prediction(ds, st, "leo", "Brighton", "over_2_5")              # 5-0: right
        before = core.family_scoreboard(ds, st)
        assert all(b["settled"] == 0 for b in before["scoreboard"])
        clock = core.advance_clock(ds, st, to="17:00")
        assert len(clock["settled"]) == 4 and all(s["correct"] for s in clock["settled"])
        board = core.family_scoreboard(ds, st)["scoreboard"]
        # Leo: 2/2 where the market expected 0.27 + 0.62 = 0.89 -> +1.11; Maria: the 18 % long shot -> +0.82
        assert [b["member"] for b in board] == ["Leo", "Maria", "Dad"]
        assert board[0]["picks_above_market_expectation"] == pytest.approx(2 - (0.266 + 0.622), abs=0.01)
        assert board[1]["picks_above_market_expectation"] == pytest.approx(1 - 0.177, abs=0.01)

    def test_memory_survives_a_new_session(self, tmp_path):
        ds = Dataset()
        core.follow_team(ds, Store(tmp_path / "h.db"), "Emelec")
        assert Store(tmp_path / "h.db").watchlist() == ["Emelec"]


class TestPlanAndReminders:
    def test_followed_team_comes_first(self, env):
        ds, st = env
        core.follow_team(ds, st, "Emelec")
        plan = core.plan_match_night(ds, st)["plan"]
        # the followed team's match always makes the plan; the plan is shown in kick-off order
        emelec = [p for p in plan if p["match"] == "Leones del Norte vs Emelec"]
        assert emelec and "you follow Emelec" in emelec[0]["why"]
        assert [p["kickoff"] for p in plan] == sorted(p["kickoff"] for p in plan)

    def test_halftime_reminder_reports_the_halftime_score(self, env):
        ds, st = env
        core.set_reminder(ds, st, "Emelec", "halftime")
        out = core.advance_clock(ds, st, to="15:00")
        assert out["reminders"] == ["Half-time in Leones del Norte vs Emelec: 0-0"]
        assert core.advance_clock(ds, st, minutes=30)["reminders"] == []  # delivered once

    def test_clock_never_goes_back(self, env):
        ds, st = env
        core.advance_clock(ds, st, to="12:00")
        with pytest.raises(core.CopilotError):
            core.advance_clock(ds, st, to="09:00")


class TestMcpServer:
    """Through the real MCP protocol (in-process transport of the official SDK)."""

    def test_tools_and_a_full_flow(self, tmp_path, monkeypatch):
        import copilot.server as server
        monkeypatch.setattr(server, "store", Store(tmp_path / "h.db"))

        async def run():
            async with Client(server.mcp) as c:
                names = {t.name for t in (await c.list_tools()).tools}
                assert {"get_matches", "get_match_insight", "get_match_card", "plan_match_night", "follow_team",
                        "predict", "family_scoreboard", "set_reminder", "advance_clock", "reset_demo"} <= names
                r = await c.call_tool("predict", {"member": "Dad", "match": "Real Madrid", "pick": "Real Madrid"})
                assert not r.is_error
                card = await c.call_tool("get_match_card", {"match": "Emelec"})
                assert [x.type for x in card.content] == ["text", "image"]
                late = await c.call_tool("advance_clock", {"to": "17:00"})
                assert "settled" in json.loads(late.content[0].text)["say"]
                bad = await c.call_tool("predict", {"member": "Dad", "match": "Real Madrid", "pick": "Real Madrid"})
                assert bad.is_error and "already started" in bad.content[0].text
        asyncio.run(run())


class TestQaV2:
    def test_advance_clock_names_only_members_with_saved_predictions(self, env):
        ds, st = env
        with pytest.raises(core.CopilotError):  # rejected: never saved, must never be mentioned
            core.make_prediction(ds, st, "ana", "Liverpool vs Chelsea", "Liverpool")
        core.make_prediction(ds, st, "dad", "Real Madrid", "Real Madrid")
        out = core.advance_clock(ds, st, to="17:00")
        assert out["members_with_settled_predictions"] == ["Dad"]
        out = core.advance_clock(ds, st, to="19:00")
        assert out["members_with_settled_predictions"] == []
        if out["finished"]:
            assert "No family prediction" in out["say"]

    @pytest.mark.parametrize("text,allowed", [
        ("We support Emelec, follow them", True), ("Follow Lazio", True), ("we're big Juventus fans", True),
        ("Stop following Emelec", True),
        ("Maria says Lazio beats Juventus and what time is Emelec?", False), ("Show me Emelec", False),
        ("Sigue a Emelec", True), ("Somos hinchas de Liga de Quito", True), ("Apoyamos al Barcelona", True),
        ("Papá cree que gana el Real Madrid, ochenta por ciento seguro", False), ("Muéstrame el siguiente partido", False),
    ])
    def test_follow_team_needs_the_users_words(self, text, allowed):
        from web.agent import FOLLOW_INTENT
        assert bool(FOLLOW_INTENT.search(text)) is allowed

    def test_new_cards_render(self, env):
        from copilot import cards
        ds, st = env
        core.follow_team(ds, st, "Emelec")
        saved = core.make_prediction(ds, st, "maria", "Juventus", "Lazio")
        for png in (cards.matches_card(core.list_matches(ds, st)["matches"], ds.teams, "07:30"),
                    cards.prediction_card(saved, core.family_predictions(ds, st), ds.teams),
                    cards.watchlist_card(core.watchlist_view(ds, st), ds.teams, "07:30"),
                    cards.watchlist_card([], ds.teams, "07:30")):
            assert png[:8] == b"\x89PNG\r\n\x1a\n"


class TestQaPhone:
    def test_results_filter_and_champion_at_the_end(self, env):
        ds, st = env
        core.make_prediction(ds, st, "maria", "Juventus", "Lazio")      # 0-3: right
        core.make_prediction(ds, st, "dad", "Real Madrid", "Sevilla")   # 4-1: wrong
        core.advance_clock(ds, st, to="19:00")
        done = core.list_matches(ds, st, status="finished")["matches"]
        assert done and all(m["status"] == "finished" for m in done)
        assert core.family_scoreboard(ds, st)["champions"] == []          # Monterrey still to play
        out = core.advance_clock(ds, st, to="00:00")                       # "fast-forward to midnight"
        assert out["now"] == "23:59" and out["matchday_complete"] and "family league" in out["say"]
        board = core.family_scoreboard(ds, st)
        assert board["final"] and board["champions"] == ["Maria"]

    def test_reminder_alone_gets_its_own_card(self, env):
        from copilot import cards
        ds, st = env
        at = core.set_reminder(ds, st, "Emelec", "halftime")["at"]          # 14:47
        core.advance_clock(ds, st, to="14:45")
        out = core.advance_clock(ds, st, minutes=2)                         # the phone test: "fast forward 2 minutes"
        assert at == "14:47" and out["reminders"] and not out["finished"] and not out["settled"]
        assert cards.reminders_card(out["reminders"], ds, out["now"])[:4] == b"\x89PNG"


class TestHouseholdLeagues:
    def test_first_morning_asks_which_leagues(self, env):
        out = core.daily_briefing(*env)
        assert out["needs_setup"] and "Which ones does the family watch" in out["say"]
        assert sum(out["available_leagues"].values()) == len(env[0].matches)

    @pytest.mark.parametrize("said,league", [("Premier", "Premier League"), ("the English league", "Premier League"),
                                             ("ecuadorian", "LigaPro Ecuador"), ("LigaPro", "LigaPro Ecuador"),
                                             ("serie a", "Serie A"), ("Mexican football", "Liga MX"),
                                             ("la liga inglesa", "Premier League"), ("la ecuatoriana", "LigaPro Ecuador"),
                                             ("fútbol italiano", "Serie A")])
    def test_league_names_as_people_say_them(self, env, said, league):
        assert core.resolve_league(env[0], said) == league

    def test_unknown_league_lists_the_real_ones(self, env):
        with pytest.raises(core.CopilotError, match="Premier League"):
            core.resolve_league(env[0], "Eredivisie")

    def test_lists_plan_and_results_follow_the_household(self, env):
        ds, st = env
        core.set_leagues(ds, st, ["Premier"])
        core.follow_team(ds, st, "Emelec")
        listed = core.list_matches(ds, st)
        leagues = {m["league"] for m in listed["matches"]}
        assert leagues == {"Premier League", "LigaPro Ecuador"} and len(listed["matches"]) == 5
        assert listed["hidden_other_leagues"] == len(ds.matches) - 5
        assert len(core.list_matches(ds, st, everything=True)["matches"]) == len(ds.matches)
        assert all(p["league"] in ("Premier League", "LigaPro Ecuador") for p in core.plan_match_night(ds, st)["plan"])
        out = core.advance_clock(ds, st, to="19:00")
        assert {f["league"] for f in out["finished"]} <= {"Premier League", "LigaPro Ecuador"}
        assert out["finished_in_other_leagues"] > 0
        brief = core.daily_briefing(ds, st)
        assert not brief["needs_setup"]

    def test_all_clears_the_filter_and_reset_forgets(self, env):
        ds, st = env
        core.set_leagues(ds, st, ["Premier", "Serie A"])
        core.set_leagues(ds, st, ["Serie A"], mode="remove")
        assert st.get_leagues() == ["Premier League"]
        core.set_leagues(ds, st, [], mode="all")
        assert len(core.list_matches(ds, st)["matches"]) == len(ds.matches)
        core.set_leagues(ds, st, ["Premier"]); st.reset()
        assert st.get_leagues() == []


class TestPredictionList:
    def test_list_shows_matches_kickoffs_and_state(self, env):
        ds, st = env
        core.make_prediction(ds, st, "maria", "Juventus", "Lazio")
        core.make_prediction(ds, st, "dad", "Real Madrid", "Real Madrid")
        out = core.list_predictions(ds, st)
        assert [p["member"] for p in out["predictions"]] == ["Maria", "Dad"]       # by kick-off: 13:45, then 14:00
        assert all(p["state"] == "pending" and p["kickoff"] for p in out["predictions"])
        assert "Juventus vs Lazio" in out["say"] and "None has been played yet" in out["say"]
        core.advance_clock(ds, st, to="17:00")
        done = core.list_predictions(ds, st)["predictions"]
        assert {p["state"] for p in done} == {"right"} and all(p["score"] for p in done)

    def test_scoreboard_before_any_result_shows_the_picks(self, tmp_path, monkeypatch):
        import copilot.server as server
        monkeypatch.setattr(server, "store", Store(tmp_path / "h.db"))

        async def run():
            async with Client(server.mcp) as c:
                await c.call_tool("predict", {"member": "Dad", "match": "Real Madrid", "pick": "Real Madrid"})
                r = await c.call_tool("family_scoreboard", {})
                assert "Dad picked Real Madrid win" in json.loads(r.content[0].text)["say"]
                r = await c.call_tool("get_predictions", {})
                assert [x.type for x in r.content] == ["text", "image"]
        asyncio.run(run())


def test_spanish_replies_never_talk_about_betting():
    from web.agent import no_betting_words
    out = no_betting_words("María apostando fuerte; Papá apuesta por el Madrid. Ya tienen sus apuestas.")
    assert "apost" not in out.lower() and "apuest" not in out.lower()


def test_spoken_replies_have_no_markdown():
    from web.agent import plain_speech
    out = plain_speech("Perfecto. **Borussia vs Hoffenheim** a las diez.\n\n- **Monterrey vs Pachuca**: *favorito*")
    assert "*" not in out and "\n" not in out and out.startswith("Perfecto. Borussia vs Hoffenheim")


def test_a_predicted_match_always_shows_even_outside_the_leagues(env):
    ds, st = env
    core.set_leagues(ds, st, ["Serie A"])
    core.make_prediction(ds, st, "mamá", "Monterrey", "over_2_5")       # Liga MX: not one of their leagues
    assert any(m["match"] == "Monterrey vs CF Pachuca" for m in core.list_matches(ds, st)["matches"])
    out = core.advance_clock(ds, st, to="22:00")
    assert any(f["match"] == "Monterrey vs CF Pachuca" for f in out["finished"])
    assert out["finished"][0]["match"] == "Monterrey vs CF Pachuca"     # the household's own match comes first


class TestOnboarding:
    def test_leagues_then_favourite_team_then_examples(self, env):
        from copilot import cards
        ds, st = env
        out = core.set_leagues(ds, st, ["Premier", "LigaPro"])
        assert "favourite team" in out["say"] and "Emelec" in out["teams_playing_today"]
        assert len(out["teams_playing_today"]) == 14
        assert cards.teams_card(out["leagues"], out["teams_playing_today"], ds.teams, [])[:4] == b"\x89PNG"
        core.follow_team(ds, st, "Emelec")
        assert "favourite team" not in core.set_leagues(ds, st, ["Serie A"], mode="add")["say"]  # asked once
        help_ = core.what_can_i_ask(ds, st)
        assert any("Emelec" in e["say_this"] for e in help_["examples"])
        assert cards.help_card(help_["examples"])[:4] == b"\x89PNG"

    def test_a_bare_team_name_answers_the_favourite_question(self):
        from web.agent import _answering_favourite_question
        asked = [{"role": "user", "content": [{"toolResult": {"toolUseId": "1", "content": [
                    {"json": {"say": "Does the family have a favourite team? ..."}}]}}]},
                 {"role": "assistant", "content": [{"text": "Which team?"}]},
                 {"role": "user", "content": [{"text": "Emelec"}]}]
        assert _answering_favourite_question(asked)
        assert not _answering_favourite_question([{"role": "user", "content": [{"text": "Emelec"}]}])


def test_prediction_comes_with_the_members_standing(env):
    ds, st = env
    first = core.make_prediction(ds, st, "maria", "Juventus", "Lazio")
    assert first["standing"] == {"pick_type": "underdog call", "league_started": False,
                                 "other_members_with_predictions": []}
    core.make_prediction(ds, st, "dad", "Real Madrid", "Sevilla")          # 4-1: wrong
    core.advance_clock(ds, st, to="17:00")
    maria = core.make_prediction(ds, st, "maria", "Monterrey", "Monterrey")["standing"]
    assert maria["league_started"] and maria["is_leader"] and maria["pick_type"] == "balanced pick"
    dad = core.make_prediction(ds, st, "dad", "Monterrey", "draw")["standing"]
    assert dad["rank"] == 2 and dad["leader"] == "Maria"
    leo = core.make_prediction(ds, st, "leo", "Monterrey", "over_2_5")["standing"]
    assert leo.get("first_settled_pick_still_to_come")


def test_follow_several_teams_including_ones_not_playing_today(env):
    ds, st = env
    r = core.follow_team(ds, st, "Arsenal, aucas, Chelsea y psg")
    assert r["teams"] == ["Arsenal", "Aucas", "Chelsea", "PSG"]
    assert st.watchlist() == ["Arsenal", "Aucas", "Chelsea", "PSG"]
    assert r["playing_today"] == ["Arsenal"] and r["not_playing_today"] == ["Aucas", "Chelsea", "PSG"]
    assert "Arsenal plays today" in r["say"] and "I'll remember them" in r["say"]
    # remembered teams with no match don't break the screens
    from copilot import cards
    view = core.watchlist_view(ds, st)
    assert cards.watchlist_card(view, ds.teams, "07:30")[:4] == b"\x89PNG"
    help_ = core.what_can_i_ask(ds, st)
    assert "Arsenal, Aucas, Chelsea and PSG" in help_["say"]
    assert any("Arsenal game" in e["say_this"] for e in help_["examples"])  # a followed team that plays today
    assert cards.help_card(help_["examples"], tuple(st.watchlist()))[:4] == b"\x89PNG"
    # unfollow by the remembered name
    r = core.follow_team(ds, st, "PSG", follow=False)
    assert r["changed"] and "PSG" not in st.watchlist()


def test_follow_single_known_team_unchanged_wording(env):
    ds, st = env
    r = core.follow_team(ds, st, "emelec")
    assert r["team"] == "Emelec" and r["say"] == "Done, the family follows Emelec."
    assert core.follow_team(ds, st, "Emelec")["changed"] is False


def test_reply_always_confirms_followed_teams():
    from web.agent import with_follow_confirmation
    r = {"changed": True, "teams": ["Arsenal", "Aucas"], "not_playing_today": ["Aucas"],
         "say": "Done, the family follows Arsenal and Aucas. Arsenal plays today; Aucas has no match on this "
                "matchday, but I'll remember it."}
    out = with_follow_confirmation("You're all set!", r)
    assert out.startswith("Done, the family follows Arsenal and Aucas.") and out.endswith("You're all set!")
    assert with_follow_confirmation("Following Arsenal and Aucas now!", r) == "Following Arsenal and Aucas now!"
    es = with_follow_confirmation("¡Todo listo!", r, "es")
    assert es.startswith("Listo, la familia sigue a Arsenal y Aucas. Aucas no juega hoy, pero lo recordaré.")
    assert with_follow_confirmation("ok", None) == "ok"


def test_derbies_are_known_and_mentioned(env):
    ds, st = env
    assert core.derby_of("Barcelona SC", "Emelec")["name"] == "Clásico del Astillero"
    assert core.derby_of("Real Madrid", "Barcelona")["name"] == "El Clásico"
    assert core.derby_of("Real Madrid", "Barcelona SC") is None  # not the Spanish one
    assert core.match_insight(ds, st, "Brighton vs Crystal Palace")["say"].startswith("It's a derby: the M23 derby!")
    r = core.rank_matches(ds, st, "derbies")
    assert [x["derby"] for x in r["ranking"]] == ["M23 derby", "Roses rivalry", "Clásico manabita"]  # kick-off order


@pytest.mark.parametrize("by,first", [("most_goals", "Borussia Mönchengladbach vs 1899 Hoffenheim"),
                                      ("fewest_goals", "Leones del Norte vs Emelec"),
                                      ("most_even", "Delfin SC vs Manta FC"),
                                      ("biggest_favourite", "Real Madrid vs Sevilla")])
def test_rank_matches(env, by, first):
    ds, st = env
    r = core.rank_matches(ds, st, by)
    assert r["ranking"][0]["match"] == first and len(r["ranking"]) == 5
    assert r["say"].endswith("Want the full card of the first one?")
    from copilot import cards
    assert cards.ranking_card(r["ranking"], ds.teams, "07:30", r["title"], r["unit"])[:4] == b"\x89PNG"


def test_rank_matches_respects_leagues_and_bad_input(env):
    ds, st = env
    core.set_leagues(ds, st, ["Serie A"])
    r = core.rank_matches(ds, st, "derbies")
    assert r["ranking"] == [] and "Derby della Madonnina" in r["famous_derbies"] and r["hidden_other_leagues"] > 0
    with pytest.raises(core.CopilotError):
        core.rank_matches(ds, st, "most_fouls")


def test_no_betting_words_in_english():
    from web.agent import no_betting_words
    out = no_betting_words("Those are your best bets. Maria beat the odds; the odds favour Madrid.", "en")
    assert out == "Those are your best picks. Maria beat the market; the chances favour Madrid."
    assert no_betting_words("Alphabet is better", "en") == "Alphabet is better"
