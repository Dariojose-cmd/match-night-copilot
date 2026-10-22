# Product Feedback — Match Night Copilot

**Primary track:** Alexa+ (self-hosted MCP server over Streamable HTTP + simulated Alexa+ experience)
**Mini-challenges:** AWS Builder · Open Source

## Which developer tools, APIs and SDKs did we use, and for what?

| Tool | Used for |
|---|---|
| **Amazon Bedrock** (Converse API with tool use, Bedrock API keys, cross-region inference profile `us.anthropic.claude-haiku-4-5-20251001-v1:0`, region us-east-2) | The agent's brain at runtime. Every utterance runs a tool-use loop against our MCP server. |
| **Claude Haiku 4.5** (on Bedrock) | Understanding requests, choosing MCP tools, and speaking short replies in English and Spanish. |
| **Model Context Protocol**: official Python SDK `mcp` 2.3.0, Streamable HTTP, protocol 2026-07-28 | Our self-hosted MCP server (14 tools, annotations, server instructions, image content). The backend also uses the SDK's client to connect to it. |
| **AWS Billing / Budgets** | A budget alert to keep the hackathon spend safe. |
| Web Speech API, Web Audio API (browser) | Voice in and out, and earcons in the Alexa+ simulation. |

## AWS Builder: which AWS services we used and how

**Amazon Bedrock** is called at runtime by `web/agent.py`.

- **How it connects:** plain HTTPS to `bedrock-runtime.us-east-2.amazonaws.com/model/{inference-profile}/converse`, authenticated with a **Bedrock API key** (bearer token, no SDK needed).
- **Request:** the system prompt, the MCP server's own instructions, the conversation and the MCP tools translated to Bedrock `toolSpec`s.
- **Tool loop:** when Claude returns `stopReason: tool_use`, we call the tool on our MCP server and send back `toolResult` blocks (JSON, or text for images). This repeats until Claude answers, up to 6 rounds.
- **Failures:** a turn that fails half-way is rolled back, so an orphan `toolUse` never reaches the next call.
- **Budgets:** we set an AWS Budget alert for cost control.

## What worked well?

- **Bedrock Converse + tool use** was reliable and fast: a full turn with Haiku 4.5, several tool calls included, takes a few seconds. The `toolUse` / `toolResult` format maps cleanly to MCP tools.
- **Bedrock API keys** removed the need for SigV4 or the AWS SDK: a single bearer header was enough for a small backend.
- **MCP Python SDK 2.3.0** gave us a working Streamable HTTP server in minutes:
  - Typed tools, `ToolAnnotations` and `Image` content.
  - The in-process `Client(server)` made it easy to test the full protocol in pytest.
  - Negotiating 2026-07-28 worked out of the box.
- **Haiku 4.5** followed structural hints well. When a tool result carries the facts (for example `members_with_settled_predictions`), it stops guessing.

## What needs work?

- **Model availability is discovered only at runtime.** Claude Sonnet 5.5 / Haiku 5.5 appear in the catalog, with "Open in playground" and ACTIVE inference profiles, but Converse returns 403 for the account (entry 10 below).
- **Region pinning of new Free-plan accounts is invisible.** Bedrock in us-east-1 shows "Region unavailable" and SCP permission errors with no explanation (entries 4–5).
- **The guides still describe the old flow.** Docs and tutorials still reference "Model access" and a region selector that new accounts don't see (entries 2 and 8).
- **Haiku sometimes adds markdown or extra sentences in a voice setting.** A Converse-level "plain speech" or output-style hint would help voice builders. We strip markdown in code.

## Onboarding (zero to hello world)

Almost all the time from sign-up to the first successful Converse call went into account and region onboarding. The code itself took minutes:

1. **Sign-up with an Amazon login** skipped the classic steps and put the account on the new Free plan, pinned to us-east-2, without saying so.
2. **Finding the region:** the hackathon materials assume us-east-1, so we lost time there until we discovered us-east-2 worked.
3. **The Anthropic use-case form** asked for fields that no guide mentions.
4. **Newer Claude models** returned 403 even though the catalog listed them, so we fell back to Haiku 4.5.

Once a model answered, building the agent loop on top of our MCP server was smooth.

## Would we build with these services again?

**Yes.** Bedrock + Claude with MCP tools is a strong, simple stack for a voice agent. The runtime was never the problem. We would only ask for clearer account, region and model-availability signals during onboarding.

## Open Source mini-challenge

- **Contribution / project repository URL:** https://github.com/Dariojose-cmd/fair-odds-audit
- **GitHub username:** `Dariojose-cmd`
- **What we did:** we created and released `fair-odds-audit`, a new MIT-licensed Python library with zero dependencies, 31 tests and CI on Python 3.9–3.13. It provides:
  1. Shin's method to remove the bookmaker margin from odds.
  2. Price value: EV, and closing line value against a fair reference.
  3. A calibration audit for any forecaster: promised vs. realised with a z-score, Brier score and expected hits.
- **How it works:** it is pure-Python numerics, a `shin()` de-vig and `audit(Forecast(...))`. Match Night Copilot uses it to build its fair probabilities and, at runtime, to audit the family league.
- **Why it matters:** naive de-vigging overstates longshots, and short-run results hide skill. Anyone who publishes probabilities — tipsters, models, or AI agents making probabilistic claims all day — can now be audited honestly with a few lines of code.

## Friction log (Bedrock onboarding)

Format: task → steps → expected vs. actual → severity → workaround → suggestion.

1. **Create an AWS account for Bedrock.** Steps: signed up with an Amazon account. Expected: the classic flow (account type, account name). Actual: landed directly on the new Free plan ($100 credits, 183 days). **Severity: Low.** Workaround: none needed. Suggestion: document the Amazon-login path in the hackathon guide.
2. **Find the region selector.** Steps: opened the console. Expected: a region selector top-right, as in every tutorial. Actual: a "projects" UI with no visible region. **Severity: Medium** (Bedrock is regional). Workaround: put the region in the console URL. Suggestion: keep a visible region indicator.
3. **Create a cost budget.** Steps: Billing → Budgets → monthly cost template. Expected: a small default for a Free-plan account. Actual: the default was 100 USD. **Severity: Low.** Workaround: set 10 USD manually. Suggestion: suggest a low default or the zero-spend template on Free plans.
4. **Open Bedrock in us-east-1** (the region the tutorials use). Expected: the model catalog. Actual: "Region United States (N. Virginia) unavailable" and an upsell, with no earlier warning. **Severity: High.** Workaround: use us-east-2, where the account is pinned. Suggestion: show the pinned region at sign-up and in the console header.
5. **Submit the Anthropic use-case form** in us-east-1. Expected: the form. Actual: permission errors from an organization policy (SCP) blocking `bedrock:GetUseCaseForModelAccess`, with no link to the region restriction. **Severity: High** (looks like a broken account). Workaround: switch to us-east-2. Suggestion: a readable message that links the SCP denial to the plan or region.
6. **Follow the hackathon guide in the console.** Expected: the console the guide shows. Actual: a banner pushing a "new Bedrock Console" that the guide doesn't mention. **Severity: Low.** Workaround: ignore it. Suggestion: align the guide with the current console.
7. **Fill in the Anthropic use-case form.** Expected: the fields the guides describe. Actual: required-looking fields (Industry, Company website URL, Intended users), with no clue whether an individual developer needs a URL. **Severity: Low.** Workaround: filled them with personal details. Suggestion: mark optional fields and add an individual/hackathon option.
8. **Enable model access.** Expected: a "Model access" page, as in the guides. Actual: no such menu; only the model catalog with a "Submit use case details" banner. **Severity: Medium.** Workaround: used the catalog. Suggestion: update docs and tutorials.
9. **Return to the right region.** Steps: clicked "Return to Ohio". Expected: a consistent region. Actual: the URL kept `region=us-east-1` while the console ran in us-east-2. **Severity: Low.** Workaround: none needed. Suggestion: keep the URL and the region in sync.
10. **Call Claude Sonnet 5.5 / Haiku 5.5 via Converse.** Expected: a response, since the catalog shows "Open in playground" and `ListInferenceProfiles` reports the `us.`/`global.` profiles ACTIVE. Actual: 403 "… is not available for this account … contact AWS Sales". There is no "Access granted" label anywhere to tell beforehand. **Severity: High** (only found at the first runtime call). Workaround: Claude Haiku 4.5, which works with the same key. Suggestion: show per-account availability in the catalog and in `ListInferenceProfiles`.
11. **Sign in and create the API key.** Expected: a normal sign-in. Actual: the console asked to "Choose AWS sessions" without a password, and minor banners appeared on the API key page ("Unable to save cookie preferences", "This information isn't currently available"). **Severity: Low.** Workaround: none needed. Suggestion: polish those messages.

## Feature requests

- **Per-account model availability in the catalog and APIs.** **Priority: Critical.** It would have saved us the most time (entry 10).
- **A voice/plain-text output hint in Converse**, so replies come without markdown and short. **Priority: Nice-to-have.**
