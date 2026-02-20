# Coach Assist v2 — Trigger-Gated Architecture

**Date:** 2026-02-20
**Status:** Design approved
**Author:** Mikkel + Claude

## Problem

Coach assist v1-v8 fires the coach LLM on every `CustomerTurnEnded` and relies on prompt-level GATE logic to decide show/skip. After 7 iterations, show rate is 31% (target: 5-10%). The core issue: evaluating "should I show something?" on every turn is too subjective for the model to apply consistently, leading to over-triggering on backchannel, duplicate suggestions, and social/rapport turns.

## Solution

Replace the evaluate-every-turn architecture with **3 specific trigger scenarios** computed by the state patcher. The coach LLM is only called when a trigger fires. When called, it always generates — no skip logic.

## Architecture

```
CustomerTurnEnded
     │
     ▼
State Patcher (LLM with tools)
     │
     ├── Regular state patch (phase, objections, checkpoints...)
     │
     ├── [optional] fire_objection_assist(params)  → state.coach_triggers
     ├── [optional] fire_momentum_assist(params)   → state.coach_triggers
     └── [optional] fire_info_card(params)          → state.coach_triggers
              │
              ▼
     state.coach_triggers populated?
              │
         NO ──┤── YES
         │         │
      (done)       ▼
              For each trigger:
              Call dedicated prompt
              with trigger params
                     │
                     ▼
              Show to seller
              (always generates)
```

## The 3 Triggers

### Trigger 1: Objection Assist (`fire_objection_assist`)

**When the state agent should call this tool:**
- An objection has been raised ≥1 seller turn ago
- The seller has already attempted a response
- The customer has not accepted (objection remains `raised` or becomes `escalated`)
- NOT on first-raise — give the seller a chance to handle it

**Tool parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `objection_id` | string | Matches objection ID in state |
| `concern` | string | The customer's actual concern in their words |
| `seller_attempts` | string[] | What the seller has already tried |
| `customer_style` | string | Communication style from customer_profile |
| `suggested_angles` | string[] | (optional) Angles the state agent thinks might work |

**Coach output:** Suggestion — words the seller can say. Acknowledges before arguing, references customer's own words, matches their communication style.

**Dedup:** Same-label mechanism. If the same objection persists after the first coach suggestion, the tool fires again and the UI updates the existing card.

### Trigger 2: Momentum Assist (`fire_momentum_assist`)

**When the state agent should call this tool — phase-specific rules:**

| Phase | Trigger condition | `missing_element` examples |
|-------|-------------------|---------------------------|
| **Discovery** | 6+ customer turns in phase, no pain identified, seller repeating similar questions or pitching prematurely | "Pain point not uncovered", "Seller pitching without discovery" |
| **Pitch** | 5+ customer turns, no buying signal, seller cycling through same value props without new traction | "No new value angle landed", "Customer not responding to current pitch" |
| **Objection handling** | 4+ turns on same objection without resolution (for conversation-level stuckness, not a single rebuttal — that's `fire_objection_assist`) | "Stuck in objection loop, needs redirect to new topic" |
| **Close** | 3+ customer turns since close attempt, customer stalling or hesitating | "Customer hesitating, needs friction removal or callback offer" |

**Tool parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `phase` | string | Current conversation phase |
| `turns_in_phase` | number | Customer turns since phase started |
| `what_seller_tried` | string[] | Summary of seller's approaches in this phase |
| `missing_element` | string | What's needed to progress |
| `customer_receptiveness` | string | How the customer is responding (passive, resistant, engaged) |

**Coach output:** Context + suggestion. A brief context line (1 sentence — why the seller might be stuck or what's missing) followed by a concrete suggestion (words to say or action to take).

### Trigger 3: Info Card (`fire_info_card`)

**When the state agent should call this tool:**
- `provider_knowledge` has just been populated (provider identified for first time)
- Customer reveals consumption/price that enables a concrete calculation
- Maximum 2 fires per conversation (initial comparison + updated with real numbers)

**Tool parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `info_type` | enum | `"provider_comparison"` / `"price_calculation"` / `"product_facts"` |
| `provider_knowledge` | object | Provider data from state |
| `customer_facts` | object[] | Relevant facts (consumption, price, contract type) |
| `campaign_pricing` | object | Campaign pricing from campaign data |
| `reason` | string | Why this info is relevant now |

**Coach output:** Data only — price comparison table, key competitive facts, value propositions. No suggested words. The experienced seller chooses how to present the data.

## Tags

Simplified from 6 → 3:

| Tag | Trigger | Output type |
|-----|---------|-------------|
| `objection` | `fire_objection_assist` | Suggestion (words to say) |
| `momentum` | `fire_momentum_assist` | Context line + suggestion |
| `info` | `fire_info_card` | Data card (tables, facts) |

Former tags absorbed:
- `opener` → `objection` (opener "nej tak" is a pre-emptive objection)
- `close` → `momentum` (close stagnation is a momentum problem)
- `price` → `info` (price comparisons are info cards)

## 3 Dedicated Coach Prompts

### Prompt A: Objection Assist
- **Input:** Trigger params, transcript excerpt, campaign data
- **Output:** Always a suggestion — words the seller can say
- **Style:** Match customer communication style, reference their words, acknowledge before arguing
- **Format:** `show|objection|<label>\n\n<response text>`
- **Key constraint:** Never repeat an approach the seller already tried (from `seller_attempts`)

### Prompt B: Momentum Assist
- **Input:** Trigger params, transcript excerpt, campaign data
- **Output:** Brief context line + suggestion
- **Style:** Actionable direction — a question to ask, a value prop to try, a transition sentence
- **Format:** `show|momentum|<label>\n\n<context line>\n\n<suggestion>`
- **Key constraint:** Context line is max 1 sentence. Suggestion is words the seller can say.

### Prompt C: Info Card
- **Input:** Trigger params (provider data, customer facts, campaign pricing)
- **Output:** Data only — price table, key facts, competitive positioning
- **Style:** Clean markdown, scannable, concrete numbers only
- **Format:** `show|info|<label>\n\n<data table/bullets>`
- **Key constraint:** Never guess prices or terms. Only use data from provider_knowledge and campaign_pricing.

## What This Eliminates

| v1-v8 problem | v2 solution |
|----------------|-------------|
| 31% show rate (target 5-10%) | Show rate controlled by trigger conditions, not prompt heuristics |
| Backchannel triggers (10% of shows) | Coach never called on backchannel — no trigger fires |
| Dedup failures (19% of shows) | Triggers are specific events, not repeated "opportunity evaluation" |
| GATE-check leak (11% of shows) | No GATE logic in prompt — coach always generates |
| Seller-on-track false positives (3%) | Coach only called when state agent detects a gap |
| Complex prompt with GATE + phase thresholds + 16 examples | 3 focused prompts, each doing one thing well |
| Every turn costs LLM inference | Only trigger turns cost inference |

## What Needs Building

1. **State patcher tool definitions** — 3 tool schemas for the state patcher LLM
2. **State patcher prompt updates** — Tool-calling guidance (when to fire each tool, per-phase stagnation rules)
3. **State model updates** — Add `coach_triggers` array to state schema
4. **3 dedicated coach prompts** — Objection assist, momentum assist, info card
5. **Middleware/runner changes** — Read `state.coach_triggers`, route to appropriate prompt
6. **Experiment runner updates** — Support new architecture for testing
7. **Tracking** — `coach_triggers_fired` history to prevent re-firing on same event

## Design Principles Carried Forward

From v2 philosophy:
- **Game-day coach, not training coach** — equip, don't teach
- **Silence as default** — architectural, not prompt-level
- **Attention budget** — fewer, higher-quality interventions
- **Words first, information when needed** — objection/momentum give words, info gives data
- **Campaign data as ground truth** — never guess prices or terms
- **Experienced seller assumption** — let seller try first, intervene only when they need help

## Open Questions

1. **Stagnation turn thresholds** — The proposed numbers (6/5/4/3) are starting points. Need to validate against the 5 test conversations.
2. **Opener handling** — Pre-emptive "nej tak" in opener: should this be `fire_objection_assist` (since it's an objection) or special-cased? Current proposal: objection assist.
3. **Model choice per prompt** — Each dedicated prompt could use a different model. Info card could potentially be deterministic (no LLM, just template + data).
4. **State patcher tool-calling cost** — Adding 3 tool definitions to the state patcher increases its context. Need to measure latency impact.
