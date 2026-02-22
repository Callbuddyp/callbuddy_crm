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

from openai import OpenAI  # noqa: E402
from services.langfuse import init_langfuse, _with_rate_limit_backoff  # noqa: E402
from services.llm_client import _PROVIDER_DEFAULTS  # noqa: E402
from utils import load_env_value  # noqa: E402
from cli_config import save_last_config, load_last_config, print_saved_summary  # noqa: E402
from run_experiments import (  # noqa: E402
    C, info, success, warn, error, header, progress,
    prompt_string, prompt_choice, prompt_confirm,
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
    "input_mode": "Input mode",
    "transcript_window": "Transcript window",
    "turn_window": "Turn window",
    "include_state": "Include state",
}


# ---------------------------------------------------------------------------
# LLM caller with function/tool calling support
# ---------------------------------------------------------------------------

def call_gate_llm(
    messages: List[Dict[str, str]],
    provider: str,
    model: str,
    tools: List[Dict],
    client_kwargs: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Call LLM with tool definitions and return content + tool_calls + timing.

    Returns {
        "content": str,
        "tool_calls": [{"name": str, "args": dict}, ...],
        "ttft_ms": float,
        "e2e_ms": float,
    }

    Supports Groq and Fireworks (OpenAI-compatible) with streaming.
    """
    merged_kw = client_kwargs or {}

    if provider == "groq":
        from groq import Groq

        api_key = load_env_value("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required")

        client = Groq(api_key=api_key)
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            tools=tools,
            temperature=merged_kw.get("temperature", 1),
            max_completion_tokens=merged_kw.get("max_completion_tokens", 8192),
            top_p=merged_kw.get("top_p", 1),
        )
        reasoning = merged_kw.get("reasoning_effort")
        if reasoning is not None:
            kwargs["reasoning_effort"] = reasoning

        t0 = time.perf_counter()
        response = client.chat.completions.create(**kwargs)
        e2e_ms = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        content = choice.message.content or ""
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                tool_calls.append({"name": tc.function.name, "args": args})

        return {"content": content, "tool_calls": tool_calls, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}

    if provider == "fireworks":
        api_key = load_env_value("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("FIREWORKS_API_KEY is required")

        client = OpenAI(api_key=api_key, base_url="https://api.fireworks.ai/inference/v1")
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            tools=tools,
            temperature=merged_kw.get("temperature", 0.6),
            max_tokens=merged_kw.get("max_tokens", 4000),
            top_p=merged_kw.get("top_p", 1),
        )

        t0 = time.perf_counter()
        response = client.chat.completions.create(**kwargs)
        e2e_ms = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        content = choice.message.content or ""
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                tool_calls.append({"name": tc.function.name, "args": args})

        return {"content": content, "tool_calls": tool_calls, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}

    # OpenAI-compatible fallback (Mistral, OpenAI, etc.)
    api_key = load_env_value("OPENAI_API_KEY")
    base_url = merged_kw.pop("base_url", None)
    client = OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
    kwargs: dict = dict(
        model=model,
        messages=list(messages),
        tools=tools,
        temperature=merged_kw.get("temperature", 0.7),
        max_tokens=merged_kw.get("max_tokens", 4000),
    )

    t0 = time.perf_counter()
    response = client.chat.completions.create(**kwargs)
    e2e_ms = (time.perf_counter() - t0) * 1000

    choice = response.choices[0]
    content = choice.message.content or ""
    tool_calls = []
    if choice.message.tool_calls:
        for tc in choice.message.tool_calls:
            args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            tool_calls.append({"name": tc.function.name, "args": args})

    return {"content": content, "tool_calls": tool_calls, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}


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
            call_id = f"call_{step}_{i}"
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
    window_str = "unlimited" if not active_window else str(active_window)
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
        transcript_window=active_window,
        tool_names=tool_names,
        run_name=run_name,
        thinking=thinking_desc,
    ))
    local_file.flush()
    success(f"TXT log: {txt_path}")

    # -------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------
    gate_decisions: List[str] = []      # decision string per customer turn
    reasoning_log: List[str] = []
    tool_calls_log: List[List[Dict]] = []
    chat_history: List[Dict] = []       # multi_turn: accumulated messages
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

        # ----- Mode-specific message construction -----
        if input_mode == "multi_turn":
            # User message: only current_state + new_transcript
            user_parts: List[str] = []
            if state_json:
                user_parts.append(f"<current_state>\n{state_json}\n</current_state>")
            user_parts.append(f"<new_transcript>\n{new_transcript}\n</new_transcript>")
            user_content = "\n\n".join(user_parts)

            # Build messages: system + windowed history + new user message
            windowed = get_windowed_history(chat_history, turn_window)
            call_messages = [
                {"role": "system", "content": system_instruction},
                *windowed,
                {"role": "user", "content": user_content},
            ]
            history_turns = len([m for m in windowed if m["role"] == "user"])
            old_transcript = ""
        else:
            # transcript_window: rebuild old_transcript with decisions
            old_end = new_start - 1
            old_transcript = build_old_transcript_with_decisions(
                utterances, old_end, labels, gate_decisions,
                customer_speaker_id=cid,
                window=transcript_window,
            )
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
            history_turns = None

        info(f"Step {step}: utterances {new_start}-{new_end}")
        print(f"  {C.DIM}{new_transcript[:120]}{'...' if len(new_transcript) > 120 else ''}{C.RESET}")
        if history_turns is not None:
            print(f"  {C.DIM}(history: {history_turns} turns){C.RESET}")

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

        # Append to chat history (multi_turn mode)
        if input_mode == "multi_turn":
            append_turn_to_history(
                chat_history, user_content, reasoning, step_tool_calls, step,
            )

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
            history_turns=history_turns,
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
        "window": active_window if active_window else "unlimited",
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
