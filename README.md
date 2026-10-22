# Match Night Copilot

**An Alexa+ football companion, powered by a self-hosted MCP server, that turns match night into a betting-free family game of probability.**

▶ **Demo video (2:43):** https://youtu.be/E3WHn4YkFqQ

A family that loves football faces the same problems every weekend:

- Twenty-odd matches across seven leagues.
- Three people arguing about who "called it".
- A voice assistant that can only read out scores.

Match Night Copilot remembers what this household cares about, plans what to watch, and runs a **family prediction league** that settles itself. The twist: you don't win by being right, you win by **beating the market's fair probability**. Calling an 18 % underdog is worth far more than backing a 79 % favourite. Along the way the family learns, without money or betting, what a probability really means and who in the house is over-confident.

![The Alexa+ simulation: a match card on screen, every MCP tool call live on the right](docs/screenshots/00_simulator.png)

> **Track:** Alexa+ (self-hosted MCP server over Streamable HTTP + a simulated Alexa+ experience)
> **Mini-challenges:** AWS Builder (Claude on Amazon Bedrock at runtime) · Open Source ([`fair-odds-audit`](https://github.com/Dariojose-cmd/fair-odds-audit), MIT)

---

## What it does

| You say | What happens |
|---|---|
| "Good morning, Alexa!" | It introduces itself in one sentence and asks which leagues the family watches. The 7 leagues of the day appear on screen. |
| "We watch the Premier League and LigaPro" | It **remembers** the leagues. The teams playing today appear as badges, and it asks for a favourite. |
| "Emelec" | It follows the team and shows **Things you can ask**. Setup is done and is remembered across sessions. |
| "What should we watch today?" | An agentic plan: followed teams first, then the most even and goal-rich games. Shown in kick-off order. |
| "Which match has the most goals?" · "Any derby today?" | A **top-5 ranking card**: most or fewest goals expected, most even, biggest favourite, or today's derbies (it knows the famous *clásicos*, from the Clásico del Astillero to El Clásico). It speaks the first one and offers its card. |
| "Tell me about Leones del Norte against Emelec" | A match card: the **market's fair chances** (bookmaker margin removed), our Poisson model as a second opinion, expected goals and likely scores. |
| "Dad thinks Real Madrid wins, 80 percent sure" | The prediction is saved with the market's fair chance. The host adds one true, playful line from the live standings ("Maria is defending her title"). |
| "What did the family predict?" | Who picked what, in which match and at what time, plus where each pick stands: to play, live, right or wrong. |
| "Remind us at half-time of the Emelec game" | A reminder. When it fires, a big HALF-TIME card shows the score. |
| "Fast-forward to midnight" | A demo time machine. Matches finish, predictions **settle automatically**, and it asks: "Want to see who won the family league?" |
| "Yes!" | **Final standings**: the champion is whoever beat the market's expectation by the most. Confetti and a fanfare follow. |

It also works **in Spanish**: an EN | ES switch makes the agent listen and answer in Latin American Spanish, while the cards stay in English.

### Screens

| | | |
|---|---|---|
| ![Leagues](docs/screenshots/01_good_morning_leagues.png) | ![Pick a team](docs/screenshots/02_pick_a_team.png) | ![Things you can ask](docs/screenshots/03_things_you_can_ask.png) |
| Good morning: which leagues? | Pick a favourite team | Things you can ask |
| ![Match card](docs/screenshots/05_match_card.png) | ![Prediction saved](docs/screenshots/06_prediction_saved.png) | ![Family predictions](docs/screenshots/07_family_predictions.png) |
| Match card: market vs model | Prediction saved | Who picked what |
| ![Half-time](docs/screenshots/08_halftime_reminder.png) | ![Results](docs/screenshots/09_results.png) | ![Champion](docs/screenshots/10_champion.png) |
| Half-time reminder | Results + settled picks | Final standings: champion |
| ![Most goals](docs/screenshots/11_most_goals.png) | ![Derbies](docs/screenshots/12_derbies.png) | ![Teams you follow](docs/screenshots/13_teams_you_follow.png) |
| Ranking: most goals expected | Derbies today | Teams you follow, even with no match today |

---

## Why it is not "just a Q&A bot"

- **It keeps state across sessions.** The household's leagues, followed teams, predictions and reminders live in SQLite behind the MCP server. Tomorrow it still knows the family supports Emelec and only watches two leagues.
- **It acts on its own.** Predictions settle themselves when matches end. Reminders fire with the half-time score. The plan ranks matches for this household. A finished matchday triggers the "who won?" question.
- **It is built for a screen.** Fifteen tools return 1280×720 cards (Echo Show style), and the voice *complements* the card in one or two sentences instead of reading it out. Several cards in one turn become a carousel. Earcons give device-like feedback.
- **It is honest about probabilities.** The market's fair chance (Shin de-vig) is always the headline and the model is only a second opinion. The family league is audited with the open-source `fair-odds-audit`, which reports right picks vs. the market's expectation, calibration ("over-confident" / "well calibrated") and the Brier score.
- **It has guardrails in code, not just in the prompt.** It never follows a team unless the user asked. It never mentions a prediction the server rejected. Spoken replies are stripped of markdown, and betting vocabulary is filtered out in English and Spanish.

---

## Architecture

```
 Browser (Echo Show-style simulator)            Backend (this repo)
 ┌───────────────────────────────┐   NDJSON    ┌───────────────────────────────┐
 │ Web Speech API: mic + voice   │ ──────────▶ │ web/app.py  (Starlette)       │
 │ cards, carousel, earcons      │ ◀────────── │ web/agent.py                  │
 │ "Under the hood": live MCP    │  live tool  │   Claude Haiku 4.5 on Amazon  │
 │ tool calls with timings       │   events    │   Bedrock (Converse + tools)  │
 └───────────────────────────────┘             │   = a real MCP *client*       │
                                               └──────────────┬────────────────┘
                                                              │ MCP, Streamable HTTP
                                                              ▼  (protocol 2026-07-28)
                                               ┌───────────────────────────────┐
                                               │ copilot/server.py  MCP server │
                                               │ 15 tools · instructions       │
                                               │ copilot/core.py   logic       │
                                               │ copilot/cards.py  Pillow cards│
                                               │ copilot/store.py  SQLite      │
                                               │ copilot/model.py  Poisson     │
                                               │ fairodds (open source) audit  │
                                               └───────────────────────────────┘
```

- **MCP server** (`copilot/server.py`): built with the official MCP Python SDK (`mcp==2.3.0`), Streamable HTTP, negotiating protocol **2026-07-28** (the track requires 2025-11-25 or later). Tools carry read-only / destructive annotations, and every result has a ready-to-speak `say` sentence. Any MCP-capable assistant (Alexa+ included) can use it directly.
- **Agent** (`web/agent.py`): for each utterance it connects to the MCP server as a client, reads the server's instructions and tool list, and runs a tool-use loop with **Claude Haiku 4.5 on Amazon Bedrock** (Converse API, Bedrock API key). Tool images go to the screen, and every tool call is streamed live to the "Under the hood" panel.
- **Simulator** (`web/static/index.html`): a single page with voice in and out, a light bar, the topbar clock, a card carousel, Web Audio earcons, the EN | ES switch and confetti. The Bedrock key never reaches the browser.

### MCP tools

| Group | Tools |
|---|---|
| Read | `get_matches` (team / league / status / everything), `get_match_insight`, `get_match_card`, `rank_matches` (most / fewest goals, most even, biggest favourite, derbies), `daily_briefing`, `what_can_i_ask` |
| Remember | `set_leagues`, `follow_team`, `predict`, `set_reminder` |
| Act | `plan_match_night`, `get_predictions`, `family_scoreboard`, `advance_clock` (demo), `reset_demo` (demo) |

---

## Run it

Requirements: Python 3.10+. For the voice demo you also need a Bedrock API key with access to Claude Haiku 4.5.

```bash
git clone <this repo> && cd match-night-copilot
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
python -m pytest                 # 63 tests, no network or keys needed

# 1) the MCP server: any MCP client can use it
python -m copilot.server         # http://127.0.0.1:8765/mcp

# 2) the Alexa+ simulation (second terminal)
cp .env.example .env             # set AWS_BEARER_TOKEN_BEDROCK and AWS_REGION
set -a; . ./.env; set +a
python -m web.app                # open http://localhost:8080 in Chrome or Edge
```

Then press **Restart demo** and tap the suggestions in order, starting with *Good morning, Alexa!* Voice input needs Chrome or Edge on `localhost` or HTTPS. Typing always works.

> **Note for judges:** to see predictions settle by themselves, make a prediction and then say or type *"Fast-forward to midnight"*: the matchday finishes, the picks settle and Alexa asks whether you want to see who won the family league.

Other useful commands:

- `python -m scripts.render_screenshots` regenerates the cards above.
- `WEB_HOST=0.0.0.0 python -m web.app` serves the demo on your LAN, for a phone or tablet.

---

## Demo data

One real Saturday of football (**18 October 2026**): 23 matches in 7 leagues (Premier League, La Liga, Serie A, Bundesliga, Ligue 1, LigaPro Ecuador and Liga MX) with their real kick-off times and final scores. The demo clock replays that day, so you can fast-forward through it.

Each match carries rounded **margin-free market probabilities**, computed with Shin's method from `fair-odds-audit`. The model uses generic attack and defence ratings. Teams are shown as coloured badges with initials: no club crests or trademarks are used.

## Built during the hackathon

Everything in this repository was written between 21 and 23 October 2026, as was the `fair-odds-audit` library.

## Open source

[`fair-odds-audit`](https://github.com/Dariojose-cmd/fair-odds-audit) (MIT) is the probability core, released as a standalone library:

- Shin de-vigging.
- Price value (EV and closing line value).
- A calibration audit for any forecaster: a person, a tipster, a model or an AI agent.

Match Night Copilot uses it at runtime to audit the family league.

*Not betting advice. Match Night Copilot never shows odds or stakes. It is a family game about probability.*
