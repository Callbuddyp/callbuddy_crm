# Gating Response Experiment Script — Design

## Overview

A standalone CLI script (`scripts/run_gating_response.py`) for testing a gating LLM setup. A gate model listens to a live sales call conversation and decides, at each customer utterance, whether to fire a signal by calling a function. No function call means nothing happened.

For now, only the gating stage is implemented. A future "gating + response" mode will chain a second LLM that generates a response when the gate fires.

## How it works

1. User selects: gate prompt (from Langfuse), model, input mode, state file
2. Script fetches the gate prompt — system instruction from prompt text, tool definitions from `prompt.config["function_declarations"]`
3. Walks the conversation step-by-step (one step per customer utterance)
4. At each step: builds a user message based on the selected input mode, calls gate LLM with function calling tools
5. If a function is called → logged with name and args
6. If no function called → logged as `NOTHING`
7. Outputs: TXT log + JSON file with all decisions

## Architecture

### Standalone script, imports from run_experiments

The script imports shared utilities from `run_experiments.py`:
- ANSI helpers: `C`, `info`, `success`, `warn`, `error`, `header`, `progress`
- CLI helpers: `prompt_string`, `prompt_choice`, `prompt_confirm`
- LLM: `call_gate_llm`, `AVAILABLE_MODELS`, `DEFAULT_MODEL_KEY`
- Conversation: `format_utterances`, `discover_state_files`, `load_state_file`, `infer_campaign_dir`, `load_conversation`, `load_speaker_map`, `speaker_label_map`, `get_customer_speaker_id`, `compute_customer_utterance_indices`
- Formatting: `fmt_footer`, `_RULE`
- Config: `save_last_config`, `load_last_config`, `print_saved_summary`

### Input modes

The CLI presents an "input mode" choice. Input modes define how context is structured in each LLM call. For now there is one input mode; more can be added later.

#### Input mode: `transcript_window`

Each LLM call is single-turn (system + one user message). The user message contains three sections:

```
<old_transcript>
[sliding window of past transcript with function call results injected inline]
</old_transcript>

<current_state>
{ ... JSON state ... }
</current_state>

<new_transcript>
[new utterances since last step]
</new_transcript>
```

**Old transcript with injected decisions:** Previous transcript with the model's function call results shown inline after each customer turn:

```
Kunden:

  Hallo?
→ NOTHING

Sælger:

  Jeg ringer fra energiselskabet...

Kunden:

  Jeg kan ikke skifte lige nu.
→ signal_objection()

Sælger:

  Okay, men lad mig forklare...

Kunden:

  Det lyder dyrt.
→ signal_objection()
```

**Sliding window:** The user configures a `transcript_window` size (number of past customer turns to include in old_transcript). 0 means unlimited (include full history). This controls how much context the model sees from earlier in the conversation.

**No multi-turn chat history:** Each call is self-contained. The model's previous decisions are visible only through the injected annotations in old_transcript.

### Tool definitions from Langfuse prompt config

The gate prompt's config contains a `function_declarations` key with OpenAI-format tool definitions:

```json
{
  "function_declarations": [
    {
      "type": "function",
      "function": {
        "name": "signal_objection",
        "description": "...",
        "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
      }
    }
  ]
}
```

The script reads this directly and passes it to `call_gate_llm()` as the `tools` parameter. No hardcoded tool definitions.

### Decision logging — generic, not mapped

Decisions are logged as raw function call names — no category mapping. This keeps the script prompt-agnostic: swap the Langfuse prompt and tool definitions, and the script works with completely different function names.

- Function called → log `function_name()` (+ args if any)
- No function called → `NOTHING`
- Summary counts by function name

### State injection

Optional (`include_state`). When enabled, each user message includes `<current_state>` from the .state.json file at the matching step.

### Config persistence

Uses `cli_config.py` with script name `"run_gating_response"`. Saved fields:
- `prompt_name`
- `model_choice`
- `input_mode`
- `transcript_window`
- `include_state`

### Output format

**TXT log** (`experiments/gating_response/<run_name>.txt`):
- File header: prompt name, version, model, conversation, state source, input mode, window size, run name
- Per step: step header with timing, messages sent box, gate decision box, reasoning box
- Footer: summary stats, decision counts

**JSON file** (`experiments/gating_response/<run_name>.json`):
- Conversation reference, state source, prompt info, model, input mode
- `decisions`: list of decision strings per step
- `reasoning`: list of reasoning strings

### CLI flow

```
$ cd scripts
$ python run_gating_response.py

==================================================
  Gating Response Experiment
==================================================

[Saved config reuse prompt if available]

Gate prompt name: <name>
Available models: ...
Select model: ...

Select input mode:
  1) transcript_window — old transcript with injected decisions + new transcript

Transcript window size (past customer turns, 0 = unlimited): 20
Include state in prompt? (Y/n): y

Select state file: ...

==================================================
  Experiment Summary
==================================================
  Prompt:       <name> (v3)
  Model:        Ministral 14B (Mistral)
  Input mode:   transcript_window (window: 20)
  Tools:        signal_objection, signal_momentum, signal_info
  Conversation: <audio_ref>
  State source: <state_file>
  ...
Proceed? (Y/n): y

[runs experiment]
```

## Files

| File | Action |
|------|--------|
| `scripts/run_gating_response.py` | Create — standalone gating experiment script |

## Future: gating + response mode

When implemented, a second mode will:
1. After the gate fires a function, call a second LLM with a response prompt (from Langfuse)
2. Each signal type maps to a separate response prompt name
3. Separate model selection for gate and response LLMs
4. Log both gate decision and response in the output
