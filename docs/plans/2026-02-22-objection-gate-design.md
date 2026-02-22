# Objection Gate Prompt Design

**Date**: 2026-02-22
**Status**: Approved

## Goal

Create a lightweight, latency-optimized prompt (`objection_gate`) that runs on GPT-OSS 120B via Baseten to detect customer objections in live sales calls. Target: <500ms E2E.

This is a stripped-down alternative to `check_move` which handles 4 signal types and runs at ~2.5s E2E. `objection_gate` only detects objections and outputs a deduplication-friendly ID.

## Approach

**Tool calling with minimal schema** on GPT-OSS 120B (Baseten).

GPT-OSS was specifically trained on tool calling (Harmony format) and matches o4-mini on TauBench. Tool calling gives structured output without relying on JSON mode (which is unreliable on GPT-OSS across providers).

### Latency budget

| Component | Time |
|-----------|------|
| TTFT (Baseten) | ~180ms |
| Output: `flag_objection(id="binding")` ~15 tokens @ 650 tok/s | ~23ms |
| Output: `no_action()` ~5 tokens @ 650 tok/s | ~8ms |
| **Total (objection)** | **~203ms** |
| **Total (no-action)** | **~188ms** |

## System Prompt

~120 tokens. "Reasoning: low" as first line to minimize internal chain-of-thought.

```
Reasoning: low

Du lytter til et salgsopkald. Vurdér kundens seneste tur.

## flag_objection
Kunden modstår SÆLGERENS tilbud. Siger nej, afviser pris, afviser at skifte.

IKKE indvending:
- Klager over nuværende udbyder
- Spørgsmål eller opklaring
- Bekræftelser, ja, persondata

## no_action
Alt andet.
```

## Tool Schema

Two tools, minimal fields. No `reasoning` parameter — biggest latency win vs check_move.

```json
[
  {
    "type": "function",
    "function": {
      "name": "flag_objection",
      "description": "Kunden modstår sælgerens tilbud.",
      "parameters": {
        "type": "object",
        "required": ["id"],
        "additionalProperties": false,
        "properties": {
          "id": {
            "type": "string",
            "description": "snake_case label: binding, pris, timing, ingen_interesse, etc."
          }
        }
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "no_action",
      "description": "Ingen indvending.",
      "parameters": {
        "type": "object",
        "required": [],
        "additionalProperties": false,
        "properties": {}
      }
    }
  }
]
```

## Input Format

Minimal context: just the new customer turn with immediate seller context before it. No old transcript, no state, no XML tags.

```
Sælger:
  Skal vi ikke bare finde en god løsning til dig?

Kunden:
  Nej, jeg er i binding, det kan jeg ikke.
```

## Deduplication

The model outputs a free-form snake_case `id` (e.g. `binding`, `pris`, `timing`, `ingen_interesse`). Deduplication happens downstream — the backend tracks which IDs have already been flagged and suppresses duplicates.

## Provider: Baseten

- OpenAI-compatible API: `https://inference.baseten.co/v1`
- Model: `openai/gpt-oss-120b`
- ~180ms TTFT, ~650 tok/s throughput
- Reasoning control via system message ("Reasoning: low"), not API parameter
- Tool calling supported (single-turn, avoids CoT preservation issues)
- Env var: `BASETEN_API_KEY`

## Integration

1. **Local prompt files**: `prompts/objection_gate/v1_prompt.txt` + `v1_tools.json`
2. **Langfuse**: Push as `objection_gate` prompt with tools in `function_declarations` config
3. **AVAILABLE_MODELS**: Add Baseten GPT-OSS 120B entry
4. **call_gate_llm**: Add Baseten provider branch (OpenAI-compatible, similar to Fireworks)
5. **run_gating_response.py**: Works as-is once Baseten is wired up

## Key Design Decisions

- **No reasoning field**: Eliminating the `reasoning` parameter from tool args saves ~30-50 output tokens per call
- **No state injection**: Dedup happens downstream, keeping input tokens minimal
- **"Reasoning: low"**: Minimizes GPT-OSS internal chain-of-thought tokens
- **Negative examples in prompt**: Explicit "NOT objection" list prevents the most common false positive (complaints about current provider)
- **Single-turn only**: Avoids Baseten's CoT preservation issues with multi-turn tool calling
