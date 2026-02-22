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
