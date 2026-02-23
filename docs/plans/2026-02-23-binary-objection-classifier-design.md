# Binary Objection Classifier — Design

## Overview

Add a text-based binary objection classifier as a new gate format in `run_gating_response.py`. Instead of function calling, the LLM outputs short reasoning followed by a YES/NO classification with an optional objection ID.

## Output Format

```
<1-2 sentence reasoning>
###
YES objection_id
```

or

```
<1-2 sentence reasoning>
###
NO
```

## Components

### 1. `call_gate_llm_text` (in `run_experiments.py`)

Separate text-only streaming function. Same provider support (Groq, Fireworks, Mistral, Baseten) but no tool schema injection, no tool_calls accumulation. Returns:

```python
{
    "content": str,      # raw text output
    "ttft_ms": float,
    "e2e_ms": float,
}
```

Simpler than `call_gate_llm` — just accumulates content chunks and timing.

### 2. `parse_binary_response` (in `run_gating_response.py`)

Parses the raw text output into a structured result:

```python
def parse_binary_response(raw: str) -> dict:
    # Returns {"answer": "YES"|"NO"|None, "reasoning": str, "id": str|None}
```

- Split on `###`
- Extract reasoning from before the delimiter
- Extract YES/NO + optional objection ID from after
- Fallback: regex search for `YES|NO` anywhere in text

### 3. Decision mapping

- `YES` + ID → `"OBJECTION:<id>"` (compatible with existing dedup/logging)
- `YES` without ID → `"OBJECTION:unknown"`
- `NO` → `"NOTHING"`
- Parse failure → `"NOTHING"` + warning logged

### 4. CLI changes in `collect_inputs`

New `gate_format` option after model selection:
- `"tool_calling"` — current behavior (default)
- `"text_binary"` — new text-based binary classifier

When `text_binary`:
- Skip `function_declarations` requirement on prompt config
- Call `call_gate_llm_text` instead of `call_gate_llm`
- Use `parse_binary_response` instead of `format_decision`

### 5. Multi-turn history

When `text_binary` + `multi_turn` mode, assistant messages in history are plain text (no tool_calls/tool role messages). `append_turn_to_history` already handles this — when `tool_calls` is empty, it appends a simple assistant text message.

### 6. Logging

Everything else unchanged: TXT log, JSON output, latency metrics, dedup by ID, parallel runs. The "Tools" line in the file header shows "text_binary (no tools)" instead of tool names.

## What stays the same

- Prompt fetching from Langfuse
- State injection
- Transcript windowing (both modes)
- Old transcript with injected decisions
- Dedup by objection ID
- TXT/JSON output format
- Parallel conversation runs
- Config persistence
