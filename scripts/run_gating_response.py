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
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    call_gate_llm_text,
    AVAILABLE_MODELS, DEFAULT_MODEL_KEY,
    format_utterances,
    discover_state_files, load_state_file, infer_campaign_dir,
    load_conversation, load_speaker_map, speaker_label_map,
    fmt_footer, _RULE, _THIN_RULE,
)
from run_state_patcher import (  # noqa: E402
    get_customer_speaker_id, compute_customer_utterance_indices,
)

# ---------------------------------------------------------------------------
# Config persistence constants
# ---------------------------------------------------------------------------
_SCRIPT_NAME = "run_gating_response"
_FIELD_LABELS = {
    "prompt_name": "Prompt",
    "model_choice": "Model key",
    "gate_format": "Gate format",
    "input_mode": "Input mode",
    "transcript_window": "Transcript window",
    "turn_window": "Turn window",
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
    history_turns: Optional[int] = None,
) -> None:
    """Write one gating experiment step to the TXT log.

    Shows: old_transcript (what context the model saw), new_transcript,
    state (if included), gate decision, and reasoning.
    For multi_turn mode, shows history turn count instead of old_transcript.
    """
    f.write(f"\n\n[Step {step} · Utterances {new_start}–{new_end}"
            f" · {ttft_ms:.0f}ms TTFT · {e2e_ms:.0f}ms E2E]\n\n")

    # Context indicator
    if history_turns is not None:
        f.write(f"    History: {history_turns} turns\n\n")
    elif old_transcript.strip():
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

    # Gate format selection
    gate_format_idx = prompt_choice("Select gate format", [
        "tool_calling — function calling (current behavior)",
        "text_binary — text output: REASONING ### YES/NO + objection ID",
    ])
    gate_format = ["tool_calling", "text_binary"][gate_format_idx]

    # Input mode selection
    input_mode_idx = prompt_choice("Select input mode", [
        "transcript_window — old transcript with injected decisions + new transcript",
        "multi_turn — chat history with user/assistant pairs",
    ])
    input_mode = ["transcript_window", "multi_turn"][input_mode_idx]

    # Window size (meaning depends on mode)
    if input_mode == "multi_turn":
        window_label = "Turn window (past user/assistant pairs, 0 = unlimited)"
    else:
        window_label = "Transcript window (past customer turns, 0 = unlimited)"
    window_str = prompt_string(window_label, default="0")
    try:
        window_value = int(window_str)
    except ValueError:
        window_value = 0

    # State inclusion
    include_state = prompt_confirm("Include state in prompt?", default=True)

    cfg: Dict[str, Any] = {
        "prompt_name": prompt_name,
        "model_choice": model_choice,
        "gate_format": gate_format,
        "input_mode": input_mode,
        "include_state": include_state,
    }
    if input_mode == "multi_turn":
        cfg["turn_window"] = window_value
    else:
        cfg["transcript_window"] = window_value
    return cfg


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


def parse_binary_response(raw: str) -> Dict[str, Any]:
    """Parse text-binary gate output: REASONING\\n###\\nYES objection_id | NO.

    Returns {"answer": "YES"|"NO"|None, "reasoning": str, "id": str|None}
    """
    parts = raw.split("###")

    if len(parts) < 2:
        # Fallback: look for YES/NO anywhere
        match = re.search(r'\b(YES|NO)\b', raw, re.IGNORECASE)
        if match:
            return {"answer": match.group(1).upper(), "reasoning": raw.strip(), "id": None}
        return {"answer": None, "reasoning": raw.strip(), "id": None}

    reasoning = parts[0].strip()
    answer_raw = parts[1].strip()

    # Extract YES/NO
    match = re.search(r'\b(YES|NO)\b', answer_raw, re.IGNORECASE)
    answer = match.group(1).upper() if match else None

    # Extract objection ID (word after YES)
    obj_id = None
    if answer == "YES":
        id_match = re.search(r'YES\s+(\S+)', answer_raw, re.IGNORECASE)
        if id_match:
            obj_id = id_match.group(1).strip().lower()

    return {"answer": answer, "reasoning": reasoning, "id": obj_id}


def format_binary_decision(parsed: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Convert parsed binary response to (decision_str, dedup_id).

    Returns tuple compatible with existing gate_decisions list and dedup logic.
    """
    answer = parsed.get("answer")
    obj_id = parsed.get("id")

    if answer == "YES":
        dedup_id = obj_id or "unknown"
        return f"OBJECTION:{dedup_id}", dedup_id
    elif answer == "NO":
        return "NOTHING", None
    else:
        # Parse failure
        warn(f"Binary parse failure: {parsed.get('reasoning', '')[:100]}")
        return "NOTHING", None


# ---------------------------------------------------------------------------
# Multi-turn chat history helpers
# ---------------------------------------------------------------------------

def get_windowed_history(chat_history: List[Dict], window: int) -> List[Dict]:
    """Return the last ``window`` turns from chat history. 0 = unlimited.

    A "turn" starts at each user message and includes everything until the
    next user message (assistant reply + optional tool-result messages).
    """
    if window <= 0 or not chat_history:
        return list(chat_history)
    turn_starts = [i for i, m in enumerate(chat_history) if m["role"] == "user"]
    if len(turn_starts) <= window:
        return list(chat_history)
    return list(chat_history[turn_starts[-window]:])


def append_turn_to_history(
    chat_history: List[Dict],
    user_content: str,
    assistant_content: str,
    tool_calls: List[Dict],
    step: int,
) -> None:
    """Append one user/assistant turn to chat history.

    When the assistant called tools, the proper OpenAI multi-turn format is
    used: assistant message with ``tool_calls`` followed by ``tool`` role
    messages carrying a dummy acknowledgement.
    """
    chat_history.append({"role": "user", "content": user_content})
    if tool_calls:
        formatted = []
        for i, tc in enumerate(tool_calls):
            call_id = f"c{step:04d}{i:04d}"  # 9 chars, alphanumeric (Fireworks requirement)
            formatted.append({
                "id": call_id,
                "type": "function",
                "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
            })
        chat_history.append({
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": formatted,
        })
        for fc in formatted:
            chat_history.append({
                "role": "tool",
                "tool_call_id": fc["id"],
                "content": "ok",
            })
    else:
        chat_history.append({"role": "assistant", "content": assistant_content})


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_gating_experiment(cfg: Dict[str, Any]) -> None:
    """Run a gating experiment with transcript_window or multi_turn input mode."""
    header("Gating Response Experiment")

    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]
    input_mode = cfg.get("input_mode", "transcript_window")
    transcript_window = cfg.get("transcript_window", 0)
    turn_window = cfg.get("turn_window", 0)
    include_state = cfg.get("include_state", True)

    # Unified window value for display
    if input_mode == "multi_turn":
        active_window = turn_window
    else:
        active_window = transcript_window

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

    gate_format = cfg.get("gate_format", "tool_calling")

    # Extract tool definitions from prompt config (only needed for tool_calling)
    if gate_format == "tool_calling":
        gate_tools = prompt_config.get("function_declarations")
        if not gate_tools:
            error("Prompt config has no 'function_declarations' key. Cannot run tool_calling gating without tools.")
            sys.exit(1)
        tool_names = [t["function"]["name"] for t in gate_tools if "function" in t]
        success(f"Tools: {', '.join(tool_names)}")
    else:
        gate_tools = None
        tool_names = ["text_binary (no tools)"]
        success("Format: text_binary (no tools)")

    # Discover state files
    customer_data_dir = _PROJECT_ROOT / "customer_data"
    state_files = discover_state_files(customer_data_dir)
    if not state_files:
        error(f"No .state.json files found under {customer_data_dir}")
        sys.exit(1)

    # Select state file(s)
    state_options = [str(f.relative_to(_PROJECT_ROOT)) for f in state_files]
    state_options.append("All (parallel)")
    state_idx = prompt_choice("Select state file", state_options)

    if state_idx == len(state_files):
        # All (parallel) selected
        selected_state_files = list(state_files)
        success(f"Selected all {len(selected_state_files)} state files (parallel)")
    else:
        selected_state_files = [state_files[state_idx]]
        success(f"State file: {selected_state_files[0].name}")

    window_str = "unlimited" if not active_window else str(active_window)

    # Summary
    header("Experiment Summary")
    print(f"  Prompt:       {C.CYAN}{prompt_name} (v{prompt_version}){C.RESET}")
    print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
    print(f"  Input mode:   {C.CYAN}{input_mode} (window: {window_str}){C.RESET}")
    print(f"  Gate format:  {C.CYAN}{gate_format}{C.RESET}")
    print(f"  Tools:        {C.CYAN}{', '.join(tool_names)}{C.RESET}")
    if len(selected_state_files) == 1:
        state_data = load_state_file(selected_state_files[0])
        audio_ref = state_data.get("conversation", "unknown")
        audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref
        campaign_dir = infer_campaign_dir(selected_state_files[0])
        conversation = load_conversation(campaign_dir, audio_stem)
        speaker_map = load_speaker_map(campaign_dir)
        cid = get_customer_speaker_id(audio_stem, speaker_map)
        utterance_indices = compute_customer_utterance_indices(conversation.utterances, cid)
        print(f"  Conversation: {C.CYAN}{audio_ref}{C.RESET} ({len(conversation.utterances)} utterances, {len(utterance_indices)} customer turns)")
        print(f"  State source: {C.CYAN}{selected_state_files[0].name}{C.RESET} ({len(state_data.get('steps', []))} state steps)")
    else:
        print(f"  Conversations: {C.CYAN}{len(selected_state_files)} state files (parallel){C.RESET}")
    print(f"  State in msg: {C.CYAN}{'yes' if include_state else 'no'}{C.RESET}")
    print()

    save_last_config(_SCRIPT_NAME, cfg)
    if not prompt_confirm("Proceed?"):
        info("Aborted.")
        sys.exit(0)

    output_dir = _PROJECT_ROOT / "experiments" / "gating_response"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def _run_single_conversation(state_path: Path) -> None:
        """Run gating experiment for a single conversation/state file."""
        state_data = load_state_file(state_path)
        audio_ref = state_data.get("conversation", "unknown")
        audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref
        initial_state = state_data.get("initial_state", {})
        steps = state_data.get("steps", [])
        if not steps:
            error(f"State file {state_path.name} has no steps, skipping.")
            return

        campaign_dir = infer_campaign_dir(state_path)
        conversation = load_conversation(campaign_dir, audio_stem)
        utterances = conversation.utterances

        speaker_map = load_speaker_map(campaign_dir)
        labels = speaker_label_map(audio_stem, speaker_map)
        cid = get_customer_speaker_id(audio_stem, speaker_map)
        utterance_indices = compute_customer_utterance_indices(utterances, cid)

        if not utterance_indices:
            error(f"No customer utterances in {audio_ref}, skipping.")
            return

        run_name = f"{audio_stem}_v{prompt_version}_{timestamp}"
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
            transcript_window=active_window,
            tool_names=tool_names,
            run_name=run_name,
            thinking=thinking_desc,
        ))
        local_file.flush()
        info(f"[{audio_stem}] TXT log: {txt_path}")

        # Main loop
        gate_decisions: List[str] = []
        reasoning_log: List[str] = []
        tool_calls_log: List[List[Dict]] = []
        chat_history: List[Dict] = []
        prev_utterance_index = -1
        step_count = 0
        ttft_samples: List[float] = []
        e2e_samples: List[float] = []
        decision_counts: Dict[str, int] = {}

        for step, utterance_index in enumerate(utterance_indices):
            new_start = prev_utterance_index + 1
            new_end = utterance_index

            new_transcript = format_utterances(utterances, new_start, new_end, labels)
            if not new_transcript.strip():
                gate_decisions.append("NOTHING")
                reasoning_log.append("")
                tool_calls_log.append([])
                prev_utterance_index = utterance_index
                continue

            current_state = initial_state
            for s in steps:
                if s["utterance_index"] <= utterance_index:
                    current_state = s["accumulated_state"]
                else:
                    break

            state_json: Optional[str] = None
            if include_state:
                state_json = json.dumps(current_state, ensure_ascii=False, indent=2)

            if input_mode == "multi_turn":
                history_user_content = f"<new_transcript>\n{new_transcript}\n</new_transcript>"
                user_parts_l: List[str] = []
                if state_json:
                    user_parts_l.append(f"<current_state>\n{state_json}\n</current_state>")
                user_parts_l.append(history_user_content)
                user_content = "\n\n".join(user_parts_l)

                windowed = get_windowed_history(chat_history, turn_window)
                call_messages = [
                    {"role": "system", "content": system_instruction},
                    *windowed,
                    {"role": "user", "content": user_content},
                ]
                history_turns = len([m for m in windowed if m["role"] == "user"])
                old_transcript = ""
            else:
                old_end = new_start - 1
                old_transcript = build_old_transcript_with_decisions(
                    utterances, old_end, labels, gate_decisions,
                    customer_speaker_id=cid,
                    window=transcript_window,
                )
                user_parts_l: List[str] = []
                if old_transcript.strip():
                    user_parts_l.append(f"<old_transcript>\n{old_transcript}\n</old_transcript>")
                if state_json:
                    user_parts_l.append(f"<current_state>\n{state_json}\n</current_state>")
                user_parts_l.append(f"<new_transcript>\n{new_transcript}\n</new_transcript>")
                user_content = "\n\n".join(user_parts_l)

                call_messages = [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_content},
                ]
                history_turns = None

            info(f"[{audio_stem}] Step {step}: utterances {new_start}-{new_end}")

            try:
                if gate_format == "text_binary":
                    llm_result = call_gate_llm_text(
                        call_messages,
                        provider=llm_provider,
                        model=llm_model,
                        client_kwargs=llm_client_kwargs,
                    )
                else:
                    llm_result = call_gate_llm(
                        call_messages,
                        provider=llm_provider,
                        model=llm_model,
                        tools=gate_tools,
                        client_kwargs=llm_client_kwargs,
                        tool_choice="required" if llm_provider == "mistral" else "auto",
                    )
                ttft_ms = llm_result["ttft_ms"]
                e2e_ms = llm_result["e2e_ms"]
                ttft_samples.append(ttft_ms)
                e2e_samples.append(e2e_ms)
            except Exception as exc:
                error(f"[{audio_stem}] Step {step} failed: {exc}")
                gate_decisions.append("NOTHING")
                reasoning_log.append("")
                tool_calls_log.append([])
                prev_utterance_index = utterance_index
                continue

            if gate_format == "text_binary":
                parsed = parse_binary_response(llm_result["content"])
                decision, _ = format_binary_decision(parsed)
                reasoning = parsed["reasoning"]
                step_tool_calls = []
            else:
                step_tool_calls = llm_result["tool_calls"]
                reasoning = llm_result["content"].strip()
                decision = format_decision(step_tool_calls)

            gate_decisions.append(decision)
            reasoning_log.append(reasoning)
            tool_calls_log.append(step_tool_calls)

            if input_mode == "multi_turn":
                append_turn_to_history(
                    chat_history, history_user_content, reasoning, step_tool_calls, step,
                )

            if gate_format == "text_binary":
                decision_counts[decision] = decision_counts.get(decision, 0) + 1
            elif step_tool_calls:
                fn_name = step_tool_calls[0]["name"]
                decision_counts[fn_name] = decision_counts.get(fn_name, 0) + 1
            else:
                decision_counts["NOTHING"] = decision_counts.get("NOTHING", 0) + 1

            if decision != "NOTHING":
                print(f"  [{audio_stem}] {C.GREEN}{decision}{C.RESET}")
            else:
                print(f"  [{audio_stem}] {C.DIM}NOTHING{C.RESET}")

            write_step(
                local_file, step, new_start, new_end, ttft_ms, e2e_ms,
                old_transcript, new_transcript, state_json,
                decision, reasoning, step_tool_calls,
                history_turns=history_turns,
            )
            local_file.flush()
            step_count += 1
            prev_utterance_index = utterance_index

            time.sleep(0.5)

        # Footer with percentile latency stats
        def _percentile(samples: List[float], p: float) -> float:
            if not samples:
                return 0.0
            s = sorted(samples)
            k = (len(s) - 1) * (p / 100)
            lo = int(k)
            hi = min(lo + 1, len(s) - 1)
            frac = k - lo
            return s[lo] + frac * (s[hi] - s[lo])

        avg_ttft = (sum(ttft_samples) / len(ttft_samples)) if ttft_samples else 0.0
        avg_e2e = (sum(e2e_samples) / len(e2e_samples)) if e2e_samples else 0.0

        ttft_p25 = _percentile(ttft_samples, 25)
        ttft_p50 = _percentile(ttft_samples, 50)
        ttft_p75 = _percentile(ttft_samples, 75)
        e2e_p25 = _percentile(e2e_samples, 25)
        e2e_p50 = _percentile(e2e_samples, 50)
        e2e_p75 = _percentile(e2e_samples, 75)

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
        local_file.write(f"\n  TTFT (ms):    p25={ttft_p25:.0f}  p50={ttft_p50:.0f}  p75={ttft_p75:.0f}  avg={avg_ttft:.0f}\n")
        local_file.write(f"  E2E  (ms):    p25={e2e_p25:.0f}  p50={e2e_p50:.0f}  p75={e2e_p75:.0f}  avg={avg_e2e:.0f}\n")
        local_file.close()

        json_output = {
            "conversation": audio_ref,
            "state_source": state_path.name,
            "prompt": f"{prompt_name} (v{prompt_version})",
            "model": model_label,
            "input_mode": input_mode,
            "gate_format": gate_format,
            "window": active_window if active_window else "unlimited",
            "decisions": gate_decisions,
            "reasoning": reasoning_log,
            "latency": {
                "ttft_ms": {"avg": avg_ttft, "p25": ttft_p25, "p50": ttft_p50, "p75": ttft_p75, "samples": ttft_samples},
                "e2e_ms": {"avg": avg_e2e, "p25": e2e_p25, "p50": e2e_p50, "p75": e2e_p75, "samples": e2e_samples},
            },
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(json_output, f, ensure_ascii=False, indent=2)

        success(f"[{audio_stem}] Done: {step_count} steps → {txt_path.name}")

    # -------------------------------------------------------------------
    # Execute: single or parallel
    # -------------------------------------------------------------------
    if len(selected_state_files) == 1:
        _run_single_conversation(selected_state_files[0])
    else:
        header(f"Running {len(selected_state_files)} conversations in parallel")
        with ThreadPoolExecutor(max_workers=len(selected_state_files)) as pool:
            futures = {
                pool.submit(_run_single_conversation, sf): sf
                for sf in selected_state_files
            }
            for future in as_completed(futures):
                sf = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    error(f"Conversation {sf.name} failed: {exc}")

    langfuse_client.flush()
    header("Done!")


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
