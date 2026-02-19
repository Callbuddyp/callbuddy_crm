# Assist Coach Prompt — Design Document

## Context

The coach assist mode is the second AI suggestion mode (after objection assist). It fires on every `CustomerTurnEnded` and decides during generation whether to show a suggestion or skip. Unlike objection assist which focuses narrowly on objection handling, the coach covers the full sales conversation: openers, discovery, pitch, objection handling, and close.

Two artifacts were produced:
1. **Philosophy doc**: `/Users/mikkeldahl/Notes/01-product/agents/coach-assist/philosophy.md`
2. **Prompt v1**: `prompts/assist_coach/v1_prompt.txt`

## Core Design Decisions

### Identity: Opportunity-Driven Game-Day Coach

The coach intervenes when it HAS something concrete to deploy — a response, a calculation, a redirect — not when it detects the seller struggling. The trigger is "I have something valuable" not "the seller needs help."

The "game-day coach" metaphor captures the distinction: tactical calls during the match, not technique explanations. The coach equips with words and data, never explains rationale.

Teaching is a side effect — by consistently modeling excellent responses, sellers absorb better patterns over time without being taught.

### Gate Logic: Positive Opportunity Test

Chose a 4-step positive gate (vs. objection assist's disqualification funnel):

1. **Have something concrete?** — Can you name a specific suggestion?
2. **Advances the sale?** — Not just "helpful" but moves forward
3. **Worth the attention cost?** — Is the seller already handling it?
4. **Already covered?** — Dedup check against `previous_suggestions` and state

The positive framing fits the coach's broader scope. Objection assist uses a disqualification funnel because objection detection has well-defined structural markers. The coach's opportunity space is wider and less structured.

### Prompt Structure: MÅL → HVORDAN → EKSEMPLER → OUTPUT_FORMAT

Rejected the objection assist structure (ROLLE → GATE → TOOLKIT → CONSTRAINTS) in favor of goal-first ordering:

- **MÅL** — Who the coach is, what it does, persona tone
- **HVORDAN** — 4-step sequential pipeline: phase → customer state → tool selection → skip/show decision
- **EKSEMPLER** — Many-shot with heavy skip ratio (~8 skip : 7 show)
- **OUTPUT_FORMAT** — Signal line format, tag rules, template variables

### 6 Tags

Expanded from the initial 4-tag proposal:

| Tag | Purpose |
|-----|---------|
| `objection` | Handling active resistance |
| `close` | Closing when customer is ready |
| `momentum` | Discovery questions, redirects, conversation steering |
| `price` | Price calculations, comparisons, savings tables |
| `info` | Product facts, legal info, competitor data |
| `opener` | Permission-seeking, pattern breakers |

### Two Output Types

- **ORD** — Scripted response the seller reads aloud or paraphrases
- **INFORMATION** — Data, calculations, markdown tables for the seller to reference

Price comparisons use markdown tables with provider comparison, estimated consumption, and annual savings.

### Information Sources: Transcript + State Together

The prompt uses both sources complementarily:
- **Transcript** — What is happening right now (current dynamic)
- **State** — Accumulated history (who the customer is, what's been tried, objections, pain points, provider knowledge)

State lags one turn. The prompt makes this explicit so the model doesn't base decisions on stale tactical data while still using state for durable context.

### HVORDAN Pipeline: Table-Based Framework

The "how" section uses a structured pipeline adapted from the user's table-based framework:

1. **TRIN 1** — Phase identification (5 phases matching state patcher)
2. **TRIN 2** — Customer state table (NEUTRAL, MODSTAND, NYSGERRIG, FAKTA, KLAR, STILSTAND)
3. **TRIN 3** — Tool selection table (SPØRGSMÅL, ANERKEND, OMDIRIGER, PITCH, BEREGN, LUK, ÅBNER)
4. **TRIN 4** — Skip/show decision (4-step gate)

### Examples: Heavy Skip Ratio from Real Conversations

15 examples total: 8 skip, 7 show. All built from real conversation transcripts (conv_1 through conv_5) with actual state data from state patcher experiments.

Show examples cover all 6 tags:
- `opener|Mønsterbryder` — Pattern breaker on blanket rejection
- `objection|Kort tidshorisont` — Redirect when timing objection meets bundled services
- `price|CUB-rabat` — Factual counter using provider_knowledge
- `info|Binding ulovligt på variabel` — Legal fact deployment
- `price|Besparelse vs LokalEnergi` — Full markdown comparison table with consumption estimate
- `momentum|Afdæk forbrug først` — Discovery redirect when seller pitches too early
- `close|Kunden er klar` — Close prompt on buying signal

## Composition

The prompt is monolithic (single file) for v1. It includes template variables at the bottom:
- `{{new_transcript}}` — Latest utterances
- `{{state}}` — Current conversation state
- `{{previous_suggestions}}` — Dedup history as `[<tag>|<label>]` entries

Campaign info injection and shared blocks are handled by the Langfuse composability layer when the prompt is deployed.

## Files

- `prompts/assist_coach/v1_prompt.txt` — The complete prompt
- `prompts/assist_coach/v1_config.json` — To be created when pushing to Langfuse
