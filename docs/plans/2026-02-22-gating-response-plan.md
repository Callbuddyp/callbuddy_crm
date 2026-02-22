# Gating Response Experiment — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create `scripts/run_gating_response.py` — a standalone CLI script that tests a gating LLM setup using function calling, with a `transcript_window` input mode that injects previous gate decisions into the transcript context.

**Architecture:** Standalone script importing shared utilities from `run_experiments.py`. Fetches gate prompt text and tool definitions from Langfuse. Walks conversations step-by-step (one per customer utterance), calling the gate LLM with function calling tools. Each call is single-turn: system message + one user message containing `<old_transcript>` (with injected decisions) + `<current_state>` + `<new_transcript>`. Results saved as TXT log + JSON.

**Tech Stack:** Python, Langfuse SDK, Groq/Fireworks/Mistral/OpenAI SDKs (via `call_gate_llm` from run_experiments)

---

### Task 1: Create script skeleton with imports and constants

**Files:**
- Create: `scripts/run_gating_response.py`

**Step 1: Write the script skeleton**

Create the file with all imports from `run_experiments.py`, sys.path setup, and config persistence constants. This mirrors the top of `run_experiments.py` but imports shared code instead of redefining it.

```python
#!/usr/bin/env python3
"""
Gating response experiment runner.

Tests a gating LLM setup: a gate model evaluates each customer turn in a
sales call and decides whether to signal (via function calling) that
intervention is needed.  Tool definitions and the gate prompt are fetched
from Langfuse.

Usage:
    cd scripts
    python run_gating_response.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# sys.path setup – allow imports from src/ and scripts/
# ---------------------------------------------------------------------------
_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
os.chdir(_PROJECT_ROOT)

from services.langfuse import init_langfuse, _with_rate_limit_backoff  # noqa: E402
from services.llm_client import _PROVIDER_DEFAULTS  # noqa: E402
from cli_config import save_last_config, load_last_config, print_saved_summary  # noqa: E402
from run_experiments import (  # noqa: E402
    C, info, success, warn, error, header, progress,
    prompt_string, prompt_choice, prompt_confirm,
    call_gate_llm,
    AVAILABLE_MODELS, DEFAULT_MODEL_KEY,
    format_utterances,
    discover_state_files, load_state_file, infer_campaign_dir,
    load_conversation, load_speaker_map, speaker_label_map,
    get_customer_speaker_id, compute_customer_utterance_indices,
    fmt_footer, _RULE, _THIN_RULE,
)

# ---------------------------------------------------------------------------
# Config persistence constants
# ---------------------------------------------------------------------------
_SCRIPT_NAME = "run_gating_response"
_FIELD_LABELS = {
    "prompt_name": "Prompt",
    "model_choice": "Model key",
    "input_mode": "Input mode",
    "transcript_window": "Transcript window",
    "include_state": "Include state",
}
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add run_gating_response.py skeleton with imports"
```

---

### Task 2: Add `build_old_transcript_with_decisions()`

**Files:**
- Modify: `scripts/run_gating_response.py`

This function builds the old_transcript with gate decisions injected inline after each customer turn. It is adapted from `build_gate_old_transcript()` in `run_experiments.py` but uses generic function call names instead of mapped category labels.

**Step 1: Write the function**

Add after the imports section:

```python
# ---------------------------------------------------------------------------
# Old transcript builder with injected gate decisions
# ---------------------------------------------------------------------------

def build_old_transcript_with_decisions(
    utterances: list,
    end_idx: int,
    labels: Dict[int, str],
    gate_decisions: List[str],
    customer_speaker_id: int,
    window: int = 0,
) -> str:
    """Build old_transcript with gate decisions inlined after each customer turn.

    Each customer turn gets the model's decision appended as an arrow annotation.
    Seller turns pass through without annotation.

    Format:
        Kunden:
          Hallo?
        → NOTHING

        Sælger:
          Jeg ringer fra...

        Kunden:
          Jeg kan ikke skifte.
        → signal_objection()

    Args:
        utterances: Full list of conversation utterances.
        end_idx: Last utterance index to include (inclusive).
        labels: Speaker id → label mapping (e.g. {1: "Sælger", 2: "Kunden"}).
        gate_decisions: List of decision strings, one per customer turn processed so far.
        customer_speaker_id: Speaker id of the customer.
        window: Number of past customer turns to include. 0 = unlimited.

    Returns:
        Formatted transcript string with injected decisions.
    """
    if end_idx < 0:
        return ""

    # First pass: collect all speaker blocks with their customer-turn index
    blocks: List[Tuple[int, str, Optional[int]]] = []  # (speaker_id, text, customer_turn_idx_or_none)
    current_speaker: Optional[int] = None
    buffer: List[str] = []
    customer_turn_count = 0

    def flush() -> None:
        nonlocal current_speaker, buffer, customer_turn_count
        if current_speaker is None or not buffer:
            return
        label = labels.get(current_speaker, f"Speaker {current_speaker}")
        text = f"{label}:\n  {' '.join(buffer)}"
        if current_speaker == customer_speaker_id:
            blocks.append((current_speaker, text, customer_turn_count))
            customer_turn_count += 1
        else:
            blocks.append((current_speaker, text, None))
        buffer = []

    for i in range(0, min(end_idx + 1, len(utterances))):
        utt = utterances[i]
        text = utt.cleaned_text
        if not text:
            continue
        if utt.speaker_id == current_speaker:
            buffer.append(text)
            continue
        flush()
        current_speaker = utt.speaker_id
        buffer = [text]
    flush()

    # Apply window: find the cut point
    total_customer_turns = customer_turn_count
    if window > 0 and total_customer_turns > window:
        # Find the customer turn index where the window starts
        window_start_turn = total_customer_turns - window
        # Find the first block that is at or after window_start_turn
        cut_idx = 0
        for i, (spk, txt, ct_idx) in enumerate(blocks):
            if ct_idx is not None and ct_idx >= window_start_turn:
                cut_idx = i
                break
        blocks = blocks[cut_idx:]

    # Second pass: format with decisions
    parts: List[str] = []
    for spk, text, ct_idx in blocks:
        if ct_idx is not None and ct_idx < len(gate_decisions):
            text += f"\n→ {gate_decisions[ct_idx]}"
        parts.append(text)

    return "\n\n".join(parts)
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add build_old_transcript_with_decisions()"
```

---

### Task 3: Add TXT log formatting helpers

**Files:**
- Modify: `scripts/run_gating_response.py`

**Step 1: Write the formatting functions**

Add the file header formatter and step block writer. The step block shows old_transcript, new_transcript, and the gate decision — so the user can see exactly what context the model received.

```python
# ---------------------------------------------------------------------------
# TXT log formatting
# ---------------------------------------------------------------------------

def fmt_file_header(
    prompt_name: str,
    prompt_version: int,
    model_label: str,
    llm_model: str,
    audio_name: str,
    state_source: str,
    input_mode: str,
    transcript_window: int,
    tool_names: List[str],
    run_name: str,
    thinking: Optional[str] = None,
) -> str:
    window_str = "unlimited" if not transcript_window else str(transcript_window)
    parts = [
        f"{_RULE}\n",
        f"  GATING RESPONSE EXPERIMENT LOG\n",
        f"{_RULE}\n",
        f"  Prompt:       {prompt_name} (v{prompt_version})\n",
        f"  Model:        {model_label} ({llm_model})\n",
    ]
    if thinking:
        parts.append(f"  Thinking:     {thinking}\n")
    parts.extend([
        f"  Input mode:   {input_mode} (window: {window_str})\n",
        f"  Tools:        {', '.join(tool_names)}\n",
        f"  Conversation: {audio_name}\n",
        f"  State source: {state_source}\n",
        f"  Run:          {run_name}\n",
        f"{_RULE}\n",
    ])
    return "".join(parts)


def write_step(
    f,
    step: int,
    new_start: int,
    new_end: int,
    ttft_ms: float,
    e2e_ms: float,
    old_transcript: str,
    new_transcript: str,
    state_json: Optional[str],
    decision: str,
    reasoning: str,
    tool_calls: List[Dict],
) -> None:
    """Write one gating experiment step to the TXT log.

    Shows: old_transcript (what context the model saw), new_transcript,
    state (if included), gate decision, and reasoning.
    """
    f.write(f"\n\n[Step {step} · Utterances {new_start}–{new_end}"
            f" · {ttft_ms:.0f}ms TTFT · {e2e_ms:.0f}ms E2E]\n\n")

    # Old transcript (context the model received)
    if old_transcript.strip():
        f.write("    ╭─ Old Transcript\n")
        for line in old_transcript.splitlines():
            f.write(f"    │  {line}\n")
        f.write("    ╰─\n\n")

    # New transcript
    f.write("    ╭─ New Transcript\n")
    for line in new_transcript.splitlines():
        f.write(f"    │  {line}\n")
    f.write("    ╰─\n\n")

    # State (if included)
    if state_json:
        # Truncate for readability in the log
        state_preview = state_json if len(state_json) < 2000 else state_json[:2000] + "\n... (truncated)"
        f.write("    ╭─ State\n")
        for line in state_preview.splitlines():
            f.write(f"    │  {line}\n")
        f.write("    ╰─\n\n")

    # Gate decision
    f.write("    ╭─ Gate Decision\n")
    if tool_calls:
        for tc in tool_calls:
            args = tc["args"]
            if args:
                args_str = ", ".join(f'{k}="{v}"' for k, v in args.items())
                f.write(f"    │  {tc['name']}({args_str})\n")
            else:
                f.write(f"    │  {tc['name']}()\n")
    else:
        f.write(f"    │  {decision}\n")
    f.write("    ╰─\n")

    # Reasoning
    if reasoning:
        f.write("\n    ╭─ Reasoning\n")
        for line in reasoning.splitlines():
            f.write(f"    │  {line}\n")
        f.write("    ╰─\n")
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add TXT log formatting for gating response"
```

---

### Task 4: Add CLI input collection

**Files:**
- Modify: `scripts/run_gating_response.py`

**Step 1: Write the input collector**

```python
# ---------------------------------------------------------------------------
# CLI input collection
# ---------------------------------------------------------------------------

def collect_inputs() -> Dict[str, Any]:
    """Collect all CLI inputs for the gating experiment."""
    prompt_name = prompt_string("Gate prompt name (from Langfuse)")
    if not prompt_name:
        error("Prompt name is required.")
        sys.exit(1)

    print(f"\n{C.BOLD}Available models:{C.RESET}")
    for key, entry in AVAILABLE_MODELS.items():
        marker = " (default)" if key == DEFAULT_MODEL_KEY else ""
        print(f"  {C.CYAN}{key}{C.RESET}) {entry['label']}{marker}")
    model_choice = prompt_string("Select model", default=DEFAULT_MODEL_KEY)
    if model_choice not in AVAILABLE_MODELS:
        error(f"Invalid choice '{model_choice}'. Using default.")
        model_choice = DEFAULT_MODEL_KEY

    # Input mode selection
    input_mode_idx = prompt_choice("Select input mode", [
        "transcript_window — old transcript with injected decisions + new transcript",
    ])
    input_mode = ["transcript_window"][input_mode_idx]

    # Transcript window size
    window_str = prompt_string(
        "Transcript window (past customer turns, 0 = unlimited)", default="0"
    )
    try:
        transcript_window = int(window_str)
    except ValueError:
        transcript_window = 0

    # State inclusion
    include_state = prompt_confirm("Include state in prompt?", default=True)

    return {
        "prompt_name": prompt_name,
        "model_choice": model_choice,
        "input_mode": input_mode,
        "transcript_window": transcript_window,
        "include_state": include_state,
    }
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add CLI input collection for gating response"
```

---

### Task 5: Add generic decision parser

**Files:**
- Modify: `scripts/run_gating_response.py`

**Step 1: Write the parser**

Generic parser that logs raw function call names — no category mapping.

```python
# ---------------------------------------------------------------------------
# Decision parsing — generic
# ---------------------------------------------------------------------------

def format_decision(tool_calls: List[Dict]) -> str:
    """Format tool calls as a decision string.

    No function called → "NOTHING"
    Function called → "function_name()" or "function_name(arg1=val1, ...)"
    Multiple functions → first one used.
    """
    if not tool_calls:
        return "NOTHING"
    tc = tool_calls[0]
    name = tc["name"]
    args = tc["args"]
    if args:
        args_str = ", ".join(f'{k}="{v}"' for k, v in args.items())
        return f"{name}({args_str})"
    return f"{name}()"
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add generic decision formatter for gating response"
```

---

### Task 6: Add the main `run_gating_experiment()` function

**Files:**
- Modify: `scripts/run_gating_response.py`

This is the core function. It follows the same structure as `run_gate_experiment()` in `run_experiments.py` but uses the transcript_window input mode (single-turn calls) instead of multi-turn chat.

**Step 1: Write the function**

```python
# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_gating_experiment(cfg: Dict[str, Any]) -> None:
    """Run a gating experiment with transcript_window input mode."""
    header("Gating Response Experiment")

    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]
    input_mode = cfg.get("input_mode", "transcript_window")
    transcript_window = cfg.get("transcript_window", 0)
    include_state = cfg.get("include_state", True)

    selected = AVAILABLE_MODELS[model_choice]
    llm_provider = selected["provider"]
    llm_model = selected["model"]
    llm_client_kwargs = selected.get("client_kwargs", {})
    model_label = selected["label"]
    success(f"Model: {model_label}")

    # Derive thinking descriptor
    _prov_defaults = _PROVIDER_DEFAULTS.get(llm_provider, {})
    _merged = {**_prov_defaults, **llm_client_kwargs}
    thinking_desc: Optional[str] = None
    if "thinking_level" in _merged:
        thinking_desc = _merged["thinking_level"]
    elif _merged.get("reasoning_effort") is not None:
        thinking_desc = f"reasoning_effort={_merged['reasoning_effort']}"
    elif "thinking_budget" in _merged:
        thinking_desc = f"budget={_merged['thinking_budget']}"

    # Init Langfuse
    langfuse_client = init_langfuse(push_to_langfuse=True)
    if langfuse_client is None:
        error("Could not initialize Langfuse. Check your .env credentials.")
        sys.exit(1)
    success("Langfuse initialized")

    # Fetch prompt — extract system instruction + tool definitions from config
    info(f"Fetching prompt '{prompt_name}'...")
    try:
        prompt_obj = _with_rate_limit_backoff(
            lambda: langfuse_client.get_prompt(name=prompt_name, type="chat")
        )
        compiled_messages = prompt_obj.compile()
        system_parts = [m["content"] for m in compiled_messages if m.get("role") == "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else ""
        if not system_instruction:
            system_instruction = "\n\n".join(m.get("content", "") for m in compiled_messages)
    except Exception:
        try:
            prompt_obj = _with_rate_limit_backoff(
                lambda: langfuse_client.get_prompt(name=prompt_name, type="text")
            )
            system_instruction = prompt_obj.compile()
        except Exception as exc:
            error(f"Failed to fetch prompt '{prompt_name}': {exc}")
            sys.exit(1)

    prompt_version = prompt_obj.version
    prompt_config = prompt_obj.config or {}
    success(f"Prompt '{prompt_name}' v{prompt_version}")

    # Extract tool definitions from prompt config
    gate_tools = prompt_config.get("function_declarations")
    if not gate_tools:
        error("Prompt config has no 'function_declarations' key. Cannot run gating experiment without tools.")
        sys.exit(1)

    tool_names = [t["function"]["name"] for t in gate_tools if "function" in t]
    success(f"Tools: {', '.join(tool_names)}")

    # Discover state files
    customer_data_dir = _PROJECT_ROOT / "customer_data"
    state_files = discover_state_files(customer_data_dir)
    if not state_files:
        error(f"No .state.json files found under {customer_data_dir}")
        sys.exit(1)

    # Select state file
    state_options = [str(f.relative_to(_PROJECT_ROOT)) for f in state_files]
    state_idx = prompt_choice("Select state file", state_options)
    state_path = state_files[state_idx]
    success(f"State file: {state_path.name}")

    # Load state data
    state_data = load_state_file(state_path)
    audio_ref = state_data.get("conversation", "unknown")
    audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref
    initial_state = state_data.get("initial_state", {})
    steps = state_data.get("steps", [])
    if not steps:
        error("State file has no steps.")
        sys.exit(1)

    # Load conversation
    campaign_dir = infer_campaign_dir(state_path)
    conversation = load_conversation(campaign_dir, audio_stem)
    utterances = conversation.utterances

    # Speaker labels
    speaker_map = load_speaker_map(campaign_dir)
    labels = speaker_label_map(audio_stem, speaker_map)
    cid = get_customer_speaker_id(audio_stem, speaker_map)
    utterance_indices = compute_customer_utterance_indices(utterances, cid)

    if not utterance_indices:
        error("No customer utterances found.")
        sys.exit(1)

    # Run name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_run = f"{audio_stem}_v{prompt_version}_{timestamp}"
    run_name = prompt_string("Run name", default=default_run)

    # Summary
    window_str = "unlimited" if not transcript_window else str(transcript_window)
    header("Experiment Summary")
    print(f"  Prompt:       {C.CYAN}{prompt_name} (v{prompt_version}){C.RESET}")
    print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
    print(f"  Input mode:   {C.CYAN}{input_mode} (window: {window_str}){C.RESET}")
    print(f"  Tools:        {C.CYAN}{', '.join(tool_names)}{C.RESET}")
    print(f"  Conversation: {C.CYAN}{audio_ref}{C.RESET} ({len(utterances)} utterances, {len(utterance_indices)} customer turns)")
    print(f"  State source: {C.CYAN}{state_path.name}{C.RESET} ({len(steps)} state steps)")
    print(f"  State in msg: {C.CYAN}{'yes' if include_state else 'no'}{C.RESET}")
    print()

    save_last_config(_SCRIPT_NAME, cfg)
    if not prompt_confirm("Proceed?"):
        info("Aborted.")
        sys.exit(0)

    # Open output files
    output_dir = _PROJECT_ROOT / "experiments" / "gating_response"
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{run_name}.txt"
    json_path = output_dir / f"{run_name}.json"

    local_file = open(txt_path, "w", encoding="utf-8")
    local_file.write(fmt_file_header(
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        model_label=model_label,
        llm_model=llm_model,
        audio_name=audio_ref,
        state_source=state_path.name,
        input_mode=input_mode,
        transcript_window=transcript_window,
        tool_names=tool_names,
        run_name=run_name,
        thinking=thinking_desc,
    ))
    local_file.flush()
    success(f"TXT log: {txt_path}")

    # -----------------------------------------------------------------------
    # Main loop — transcript_window input mode
    # -----------------------------------------------------------------------
    gate_decisions: List[str] = []      # decision string per customer turn
    reasoning_log: List[str] = []
    tool_calls_log: List[List[Dict]] = []
    prev_utterance_index = -1
    step_count = 0
    total_ttft = 0.0
    total_e2e = 0.0
    decision_counts: Dict[str, int] = {}

    for step, utterance_index in enumerate(utterance_indices):
        new_start = prev_utterance_index + 1
        new_end = utterance_index

        # Build new_transcript
        new_transcript = format_utterances(utterances, new_start, new_end, labels)
        if not new_transcript.strip():
            warn(f"Step {step}: empty transcript (idx {new_start}-{new_end}), skipping")
            gate_decisions.append("NOTHING")
            reasoning_log.append("")
            tool_calls_log.append([])
            prev_utterance_index = utterance_index
            continue

        # Build old_transcript with injected decisions (up to previous step)
        old_end = new_start - 1
        old_transcript = build_old_transcript_with_decisions(
            utterances, old_end, labels, gate_decisions,
            customer_speaker_id=cid,
            window=transcript_window,
        )

        # Look up accumulated state for this step
        current_state = initial_state
        for s in steps:
            if s["utterance_index"] <= utterance_index:
                current_state = s["accumulated_state"]
            else:
                break

        state_json: Optional[str] = None
        if include_state:
            state_json = json.dumps(current_state, ensure_ascii=False, indent=2)

        # Build single-turn user message
        user_parts: List[str] = []
        if old_transcript.strip():
            user_parts.append(f"<old_transcript>\n{old_transcript}\n</old_transcript>")
        if state_json:
            user_parts.append(f"<current_state>\n{state_json}\n</current_state>")
        user_parts.append(f"<new_transcript>\n{new_transcript}\n</new_transcript>")
        user_content = "\n\n".join(user_parts)

        call_messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ]

        info(f"Step {step}: utterances {new_start}-{new_end}")
        print(f"  {C.DIM}{new_transcript[:120]}{'...' if len(new_transcript) > 120 else ''}{C.RESET}")

        # Call LLM
        try:
            llm_result = call_gate_llm(
                call_messages,
                provider=llm_provider,
                model=llm_model,
                tools=gate_tools,
                client_kwargs=llm_client_kwargs,
            )
            ttft_ms = llm_result["ttft_ms"]
            e2e_ms = llm_result["e2e_ms"]
            total_ttft += ttft_ms
            total_e2e += e2e_ms
        except Exception as exc:
            error(f"Step {step} failed: {exc}")
            gate_decisions.append("NOTHING")
            reasoning_log.append("")
            tool_calls_log.append([])
            prev_utterance_index = utterance_index
            continue

        step_tool_calls = llm_result["tool_calls"]
        reasoning = llm_result["content"].strip()
        decision = format_decision(step_tool_calls)

        # Track
        gate_decisions.append(decision)
        reasoning_log.append(reasoning)
        tool_calls_log.append(step_tool_calls)

        # Count by function name (or NOTHING)
        if step_tool_calls:
            fn_name = step_tool_calls[0]["name"]
            decision_counts[fn_name] = decision_counts.get(fn_name, 0) + 1
        else:
            decision_counts["NOTHING"] = decision_counts.get("NOTHING", 0) + 1

        # Console output
        if decision != "NOTHING":
            print(f"  {C.GREEN}{decision}{C.RESET}")
        else:
            print(f"  {C.DIM}NOTHING{C.RESET}")
        if reasoning:
            print(f"  {C.DIM}  {reasoning[:100]}{'...' if len(reasoning) > 100 else ''}{C.RESET}")
        print()

        # Write to TXT log
        write_step(
            local_file, step, new_start, new_end, ttft_ms, e2e_ms,
            old_transcript, new_transcript, state_json,
            decision, reasoning, step_tool_calls,
        )
        local_file.flush()
        step_count += 1
        prev_utterance_index = utterance_index
        progress(step + 1, len(utterance_indices), f"utt={utterance_index}")

        time.sleep(0.5)

    # -------------------------------------------------------------------
    # Footer
    # -------------------------------------------------------------------
    avg_ttft = (total_ttft / step_count) if step_count else 0.0
    avg_e2e = (total_e2e / step_count) if step_count else 0.0
    local_file.write(fmt_footer(
        completed=step_count,
        failed=len(utterance_indices) - step_count,
        total=len(utterance_indices),
        avg_ttft=avg_ttft,
        avg_e2e=avg_e2e,
    ))
    local_file.write(f"\n  Input mode:   {input_mode}\n")
    local_file.write(f"  Window:       {window_str}\n")
    local_file.write(f"  Decisions:    {', '.join(f'{k}={v}' for k, v in sorted(decision_counts.items()))}\n")
    local_file.close()

    # Save JSON
    json_output = {
        "conversation": audio_ref,
        "state_source": state_path.name,
        "prompt": f"{prompt_name} (v{prompt_version})",
        "model": model_label,
        "input_mode": input_mode,
        "transcript_window": transcript_window if transcript_window else "unlimited",
        "decisions": gate_decisions,
        "reasoning": reasoning_log,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_output, f, ensure_ascii=False, indent=2)

    success(f"Done: {step_count} steps → {txt_path}")
    success(f"JSON: {json_path}")

    # Print summary
    header("Gating Experiment Complete")
    print(f"  Input mode: {C.CYAN}{input_mode} (window: {window_str}){C.RESET}")
    print(f"  Steps:      {C.CYAN}{step_count}{C.RESET}")
    if decision_counts:
        for fn_name, count in sorted(decision_counts.items()):
            color = C.GREEN if fn_name != "NOTHING" else C.DIM
            pct = int(100 * count / step_count) if step_count else 0
            print(f"  {color}{fn_name}: {count} ({pct}%){C.RESET}")
    if step_count > 0:
        print(f"  Avg TTFT:   {C.CYAN}{avg_ttft:.0f}ms{C.RESET}")
        print(f"  Avg E2E:    {C.CYAN}{avg_e2e:.0f}ms{C.RESET}")

    langfuse_client.flush()
    header("Done!")
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add run_gating_experiment() main loop"
```

---

### Task 7: Add `main()` entry point with config persistence

**Files:**
- Modify: `scripts/run_gating_response.py`

**Step 1: Write the main function**

```python
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    header("Gating Response Experiment")

    # Config reuse
    saved = load_last_config(_SCRIPT_NAME)
    if saved:
        header("Saved Configuration")
        print_saved_summary(saved, _FIELD_LABELS)
        if prompt_confirm("Reuse this configuration?"):
            cfg = saved
        else:
            cfg = None
    else:
        cfg = None

    if cfg is None:
        cfg = collect_inputs()

    run_gating_experiment(cfg)


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add scripts/run_gating_response.py
git commit -m "feat: add main() with config persistence for gating response"
```

---

### Task 8: Smoke test

**Step 1: Verify the script imports work**

```bash
cd /Users/mikkeldahl/callbuddy_service/scripts
python -c "import run_gating_response; print('imports ok')"
```

Expected: `imports ok` (no import errors)

**Step 2: Run a quick test with the full CLI**

This requires a Langfuse prompt with `function_declarations` in its config and at least one `.state.json` file in `customer_data/`.

```bash
cd /Users/mikkeldahl/callbuddy_service/scripts
python run_gating_response.py
```

Walk through the CLI. Verify:
- Prompt is fetched and tools are extracted from config
- State file is selectable
- Old transcript shows injected decisions in the TXT log
- JSON file contains decisions and reasoning
- Console output shows gate decisions with colors

**Step 3: Fix any issues and commit**

```bash
git add scripts/run_gating_response.py
git commit -m "fix: smoke test fixes for gating response"
```

---

## Files modified

| File | Changes |
|------|---------|
| `scripts/run_gating_response.py` | Created — standalone gating experiment script (~350 lines) |

## Reference files (read-only)

| File | Why |
|------|-----|
| `scripts/run_experiments.py:2387-2442` | `build_gate_old_transcript()` — reference for old_transcript construction |
| `scripts/run_experiments.py:2616-2671` | `_write_gate_step()` — reference for TXT step formatting |
| `scripts/run_experiments.py:2673-3025` | `run_gate_experiment()` — reference for the full experiment loop pattern |
| `scripts/run_experiments.py:350-557` | `call_gate_llm()` — the LLM function imported and reused |
| `scripts/run_experiments.py:2570-2613` | `_collect_gate_inputs()` — reference for CLI input pattern |
| `scripts/cli_config.py` | Config persistence helpers |
| `docs/plans/2026-02-22-gating-response-design.md` | Design document |
