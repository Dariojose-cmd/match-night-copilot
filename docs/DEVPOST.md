# Match Night Copilot — Devpost submission text

> Copy each section into the matching Devpost field.

**Tagline (one line):** An Alexa+ football companion that turns match night into a family game of probability, with no betting.

**Primary track:** Alexa+ (self-hosted MCP server over Streamable HTTP, demonstrated through a simulated Alexa+ experience)
**Mini-challenges:** AWS Builder · Open Source

---

## Inspiration

On a Saturday in our house there are more than twenty matches across seven leagues. Everyone has an opinion, and nobody remembers who actually "called it". Voice assistants can read out a score, but they don't know which teams this family cares about. They don't keep track of Dad's bold prediction either. Sports apps that do talk about probabilities usually want you to bet.

We wanted the opposite: an assistant for the living room that knows the household, plans the night, and turns everyone's opinions into a **friendly prediction league that teaches what a probability really means**. The winner is not whoever guesses most. It is whoever **beats the market's fair expectation**: calling an 18 % underdog counts for much more than backing a 79 % favourite.

## What it does

Match Night Copilot is a football companion for an Echo Show-style device:

- **Guided first-time setup.** "Good morning, Alexa!" makes it introduce itself in one sentence and ask which leagues the family watches. Next it shows that day's teams as badges and asks for a favourite. Last, it shows *Things you can ask*. All of it is **remembered across sessions**.
- **A plan for this household.** "What should we watch today?" puts the followed teams first, then the most even and goal-rich games, in kick-off order. Lists, plans and results only show the family's leagues, the teams they follow (even several at once, and teams with no match today) and any match someone predicted on. "Show me all matches" shows the rest.
- **Smart rankings.** "Which match has the most goals?", "the most even?", "the biggest favourite?", "any derby today?" each bring a top-5 card. It knows the famous derbies (*clásicos*), from the Clásico del Astillero to El Clásico, and mentions them whenever one is on.
- **Honest match insight.** The headline is always the **market's fair chance**, with the bookmaker margin removed by Shin's method. A small Poisson model is only a second opinion. The card also shows expected goals and likely scores.
- **A family prediction league.** "Dad thinks Real Madrid wins, 80 percent sure" saves the pick with the market's fair chance at that moment. The host adds one *true* line from the live standings ("Maria is defending her title"). Predictions close at kick-off and **settle themselves** after the final whistle.
- **Learning by playing.** The league is audited with our open-source library. It compares right picks with what the market expected, rates each member's calibration (over-confident or well calibrated) and gives a Brier score.
- **Reminders.** "Remind us at half-time of the Emelec game" leads to a big HALF-TIME card with the score when it fires.
- **A demo time machine.** "Fast-forward to midnight" makes matches finish and predictions settle, then it asks *"Want to see who won the family league?"* The answer is final standings, a champion, confetti and a fanfare.
- **Built for a screen.** There are 1280×720 cards for every answer. The voice complements the card in one or two sentences instead of reading it. Several cards in one turn become a carousel, and earcons give device-like feedback.
- **English and Spanish.** An EN | ES switch makes the agent listen and answer in Latin American Spanish. The cards stay in English.
- **Under the hood, live.** A side panel shows every MCP tool call the agent makes, with its arguments and duration, as it happens.

## How we built it

- **Self-hosted MCP server** with the official MCP Python SDK (`mcp` 2.3.0), served over **Streamable HTTP** and negotiating protocol **2026-07-28** (the track requires 2025-11-25 or later).
  - It has **15 tools** with read-only and destructive annotations, server instructions for agents, and a ready-to-speak `say` sentence in every result.
  - The household memory (leagues, followed teams, predictions, reminders, demo clock) lives in **SQLite**.
  - The cards are drawn with **Pillow**. Teams appear as initial badges, so no club trademarks are used.
- **The agent**: **Claude Haiku 4.5 on Amazon Bedrock** through the Converse API with tool use, authenticated with a Bedrock API key.
  - For every utterance the backend connects to our MCP server as a real **MCP client**, reads its instructions and tools, and runs the tool loop.
  - Tool images go to the screen, and tool events stream to the browser as NDJSON.
- **The Alexa+ simulation**: a single web page.
  - The Web Speech API handles microphone and voice, in English and Spanish.
  - It shows a light bar, a card carousel, earcons synthesized with Web Audio (no audio files), confetti and the live tool panel.
  - The Bedrock key stays on the server.
- **Guardrails in code, not only in the prompt**:
  - It only follows a team when the user's own words ask for it.
  - Failed tool turns are rolled back.
  - Markdown is stripped from spoken replies, and betting words are filtered out in English and Spanish.
  - "Midnight" means the end of the matchday.
- **Open source**: the probability core is [`fair-odds-audit`](https://github.com/Dariojose-cmd/fair-odds-audit) (MIT, CI on Python 3.9–3.13). It provides Shin de-vigging, price value (EV/CLV) and a calibration audit for any forecaster. The demo dataset's fair probabilities were computed with it, and the family league is audited with it at runtime.
- **Demo data**: a real Saturday (18 Oct 2026), 23 matches in 7 leagues with their real kick-offs and final scores, so the time machine replays a real day.
- **Quality**: 63 automated tests run through the real MCP protocol. On top of that, two QA rounds and hands-on testing from a phone; every reported issue was fixed.

## Challenges we ran into

- **Getting the model to stay truthful in a chatty role.** In early versions it talked about a prediction the server had *rejected*, followed teams nobody asked for, and invented a "confidence". We fixed each of these at the source:
  - The tool results now state exactly which members have settled predictions.
  - A code-level check blocks `follow_team` unless the user asked for it.
  - Picks are named by team, which removed the home/away mix-ups.
- **Designing voice for a screen.** Reading 23 scores aloud is useless. We moved the detail into cards, kept speech to one or two sentences, showed one match per turn ("Want the next one?"), and added a carousel when a turn produces several cards.
- **Too much football.** Seven leagues flood the screen. Remembering the household's leagues and teams, while always including any match someone predicted on, made every list fit on one card.
- **Bedrock onboarding.** Our account was pinned to us-east-2 without warning, and newer Claude models showed as available but returned 403 at runtime. Details are in our friction log.

## Accomplishments that we're proud of

- The family league rewards **beating the market**, not just being right, and audits calibration with a real statistical library. A family can learn something from the game without betting a cent.
- A real **MCP server** that any MCP-capable assistant can use, plus a real **MCP client** agent on Bedrock, with every tool call visible live.
- A complete, coherent product loop: setup, plan, insight, predictions, reminders, results and champion. It works in **two languages**.
- Shipping a standalone, tested **open-source library** alongside the product.

## What we learned

- With agents, the best fixes are **structural**: tell the model the facts it needs inside the tool result, and enforce the important rules in code.
- Voice on a screen device is its own design discipline: speak the highlight and show the detail.
- Probabilities become intuitive when they are personal: "Maria beat the market by 0.8 picks" teaches more than any chart.

## What's next

- Publish it as an Alexa+ integration for real households, with live fixtures and odds from a licensed data provider.
- Lineups, key players and injury news from a licensed data provider, so Alexa can say whether the star plays tonight.
- Morning push briefings ("Emelec plays at 2 pm, want a reminder?") and weekly family leagues with season-long calibration.
- More leagues, more languages, and kid-friendly explanations of probability right in the cards.

## Built with

`amazon-bedrock` · `claude-haiku-4.5` · `model-context-protocol` · `mcp-python-sdk` · `streamable-http` · `python` · `starlette` · `uvicorn` · `httpx` · `sqlite` · `pillow` · `web-speech-api` · `web-audio-api` · `javascript` · `fair-odds-audit`

## Links

- Code repository (private, shared with testing@devpost.com and the Amazon team): *<add URL>*
- Open-source library: https://github.com/Dariojose-cmd/fair-odds-audit
- Demo video: *<add YouTube URL>*
