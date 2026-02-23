#!/usr/bin/env python3
"""
Generic Langfuse experiment runner.

Takes any dataset + any prompt + any model, runs the LLM against each dataset
item, and logs results to Langfuse using the experiments SDK (item.run()
context manager).  This enables comparing different prompt/model combinations
on the same dataset in Langfuse's experiment UI.

Usage:
    cd scripts
    python run_experiments.py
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
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# sys.path setup – allow imports from src/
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
from models.conversation import Conversation, Utterance  # noqa: E402
from services.langfuse import init_langfuse, _with_rate_limit_backoff  # noqa: E402
from services.llm_client import get_llm_client, _retry_on_rate_limit, _PROVIDER_DEFAULTS  # noqa: E402
from utils import load_env_value  # noqa: E402
from cli_config import save_last_config, load_last_config, print_saved_summary  # noqa: E402

# ---------------------------------------------------------------------------
# Config persistence constants
# ---------------------------------------------------------------------------
_SCRIPT_NAME = "run_experiments"
_FIELD_LABELS = {
    "experiment_mode": "Mode",
    "prompt_name": "Prompt",
    "model_choice": "Model key",
    "dataset_name": "Dataset name",
    "campaign_path": "Campaign path",
}

# ---------------------------------------------------------------------------
# ANSI color helpers
# ---------------------------------------------------------------------------

class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    CYAN = "\033[36m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"


def info(msg: str) -> None:
    print(f"{C.CYAN}[info]{C.RESET} {msg}")


def success(msg: str) -> None:
    print(f"{C.GREEN}[ok]{C.RESET} {msg}")


def warn(msg: str) -> None:
    print(f"{C.YELLOW}[warn]{C.RESET} {msg}")


def error(msg: str) -> None:
    print(f"{C.RED}[error]{C.RESET} {msg}")


def header(msg: str) -> None:
    print(f"\n{C.BOLD}{C.MAGENTA}{'=' * 50}")
    print(f"  {msg}")
    print(f"{'=' * 50}{C.RESET}\n")


def progress(current: int, total: int, label: str = "") -> None:
    width = 30
    filled = int(width * current / total) if total else width
    bar = "#" * filled + "-" * (width - filled)
    pct = int(100 * current / total) if total else 100
    end = "\n" if current == total else "\r"
    print(f"  [{bar}] {pct:3d}% ({current}/{total}) {label}", end=end, flush=True)


# ---------------------------------------------------------------------------
# Local result file formatting
# ---------------------------------------------------------------------------

_RULE = "=" * 80
_THIN_RULE = "\u2500" * 80  # ────


def fmt_file_header(
    dataset_name: str,
    prompt_name: str,
    prompt_version: int,
    model_label: str,
    llm_model: str,
    num_items: int,
    run_name: str,
) -> str:
    return (
        f"{_RULE}\n"
        f"  EXPERIMENT LOG\n"
        f"{_RULE}\n"
        f"  Dataset:      {dataset_name}\n"
        f"  Prompt:       {prompt_name} (v{prompt_version})\n"
        f"  Model:        {model_label} ({llm_model})\n"
        f"  Items:        {num_items}\n"
        f"  Run:          {run_name}\n"
        f"{_RULE}\n"
    )


def fmt_item_input(item_input: dict) -> str:
    parts: list[str] = []
    for key, value in item_input.items():
        if isinstance(value, (dict, list)):
            parts.append(f"{key}:\n  {json.dumps(value, ensure_ascii=False, indent=2)}")
        else:
            parts.append(f"{key}:\n  {value}")
    return "\n\n".join(parts)


def fmt_item_block(
    idx: int, total: int, ttft_ms: float, e2e_ms: float,
    item_input: dict, output: str,
) -> str:
    return (
        f"{_THIN_RULE}\n"
        f"[Item {idx}/{total} \u00b7 {ttft_ms:.0f}ms TTFT \u00b7 {e2e_ms:.0f}ms E2E]\n\n"
        f"\u2500\u2500 Input \u2500\u2500\n"
        f"{fmt_item_input(item_input)}\n\n"
        f"\u2500\u2500 Output \u2500\u2500\n"
        f"{output}\n"
        f"{_THIN_RULE}\n"
    )


def fmt_item_error(idx: int, total: int, item_input: dict, err: str) -> str:
    return (
        f"{_THIN_RULE}\n"
        f"[Item {idx}/{total} \u00b7 FAILED]\n\n"
        f"\u2500\u2500 Input \u2500\u2500\n"
        f"{fmt_item_input(item_input)}\n\n"
        f"\u2500\u2500 Error \u2500\u2500\n"
        f"{err}\n"
        f"{_THIN_RULE}\n"
    )


def fmt_footer(completed: int, failed: int, total: int, avg_ttft: float, avg_e2e: float) -> str:
    return (
        f"\n{_RULE}\n"
        f"  SUMMARY\n"
        f"{_RULE}\n"
        f"  Completed: {completed} / {total}\n"
        f"  Failed:    {failed}\n"
        f"  Avg TTFT:  {avg_ttft:.0f}ms\n"
        f"  Avg E2E:   {avg_e2e:.0f}ms\n"
        f"{_RULE}\n"
    )


# ---------------------------------------------------------------------------
# CLI input helpers
# ---------------------------------------------------------------------------

def prompt_string(question: str, default: str = "", prefix: str = "") -> str:
    suffix = f" [{prefix}{default}]" if default else ""
    raw = input(f"{C.BOLD}{question}{suffix}: {C.RESET}").strip()
    if not raw:
        return default
    return raw


def prompt_confirm(question: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = input(f"{C.BOLD}{question} ({hint}): {C.RESET}").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes")


def prompt_choice(question: str, options: List[str]) -> int:
    """Present numbered options, return 0-based index of selected option."""
    print(f"\n{C.BOLD}{question}{C.RESET}")
    for i, opt in enumerate(options):
        print(f"  {C.CYAN}{i + 1}{C.RESET}) {opt}")
    while True:
        raw = input(f"{C.BOLD}Select [1-{len(options)}]: {C.RESET}").strip()
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(options):
                return idx
        except ValueError:
            pass
        error(f"Invalid choice. Enter 1-{len(options)}.")


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

AVAILABLE_MODELS = {
    "1": {"provider": "groq", "model": "openai/gpt-oss-120b", "label": "GPT-OSS 120B (Groq)"},
    "2": {"provider": "groq", "model": "moonshotai/kimi-k2-instruct-0905", "label": "Kimi K2 Instruct (Groq)", "client_kwargs": {"reasoning_effort": None}},
    "3": {"provider": "gemini", "model": "gemini-3-flash-preview", "label": "Gemini 3 Flash (Minimal Thinking)", "client_kwargs": {"thinking_level": "minimal"}},
    "4": {"provider": "gemini", "model": "gemini-3-flash-preview", "label": "Gemini 3 Flash (Low Thinking)", "client_kwargs": {"thinking_level": "low"}},
    "5": {"provider": "fireworks", "model": "accounts/fireworks/models/kimi-k2-thinking", "label": "Kimi K2 Thinking (Fireworks)", "client_kwargs": {"max_tokens": 32768}},
    "6": {"provider": "fireworks", "model": "accounts/fireworks/models/kimi-k2-instruct-0905", "label": "Kimi K2 Instruct (Fireworks)"},
    "7": {"provider": "gemini-low", "model": "gemini-3-flash-preview", "label": "Gemini 3 Flash (Low Thinking)"},
    "10": {"provider": "gemini-medium", "model": "gemini-3-flash-preview", "label": "Gemini 3 Flash (Medium Thinking)"},
    "8": {"provider": "fireworks-lite", "model": "accounts/fireworks/models/kimi-k2-thinking", "label": "Kimi K2 Thinking (Fireworks, Budget 1024)"},
    "9": {"provider": "fireworks", "model": "accounts/fireworks/models/glm-4p7-flash", "label": "GLM-4p7 Flash (Fireworks)"},
    "11": {"provider": "fireworks", "model": "accounts/fireworks/models/gpt-oss-20b", "label": "GPT-OSS 20B (Fireworks)"},
    "12": {"provider": "groq", "model": "openai/gpt-oss-20b", "label": "GPT-OSS 20B (Groq)", "client_kwargs": {"reasoning_effort": None}},
    "13": {"provider": "mistral", "model": "ministral-14b-latest", "label": "Ministral 14B (Mistral)", "client_kwargs": {"temperature": 0.7, "max_tokens": 2048}},
    "14": {"provider": "mistral", "model": "ministral-8b-latest", "label": "Ministral 8B (Mistral)", "client_kwargs": {"temperature": 0.7, "max_tokens": 2048}},
    "15": {"provider": "mistral", "model": "ministral-3b-latest", "label": "Ministral 3B (Mistral)", "client_kwargs": {"temperature": 0.7, "max_tokens": 2048}},
    "16": {"provider": "groq", "model": "qwen/qwen3-32b", "label": "Qwen3 32B (Groq)", "client_kwargs": {"reasoning_effort": None}},
    "17": {"provider": "groq", "model": "openai/gpt-oss-120b", "label": "GPT-OSS 120B Low Reasoning (Groq)", "client_kwargs": {"reasoning_effort": "low"}},
    "18": {"provider": "fireworks", "model": "accounts/fireworks/models/gpt-oss-120b", "label": "GPT-OSS 120B Low Reasoning (Fireworks)", "client_kwargs": {"reasoning_prefix": "Reasoning: low"}},
    "19": {"provider": "fireworks-lite", "model": "accounts/fireworks/models/gpt-oss-120b", "label": "GPT-OSS 120B Budget 1024 (Fireworks)", "client_kwargs": {"reasoning_prefix": "Reasoning: high"}},
    "20": {"provider": "baseten", "model": "openai/gpt-oss-120b", "label": "GPT-OSS 120B (Baseten)"},
}
DEFAULT_MODEL_KEY = "1"


@_retry_on_rate_limit
def call_llm(
    messages: List[Dict[str, str]],
    provider: str,
    model: str,
    client_kwargs: Optional[Dict] = None,
    response_format: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Call LLM and return content + timing metrics (TTFT / E2E).

    Returns {"content": str, "ttft_ms": float, "e2e_ms": float}.
    Uses streaming for Groq to measure real TTFT.
    """
    if provider == "groq":
        from groq import Groq

        api_key = load_env_value("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required")

        groq_client = Groq(api_key=api_key)

        merged_kw = client_kwargs or {}
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 1),
            max_completion_tokens=merged_kw.get("max_completion_tokens", 8192),
            top_p=merged_kw.get("top_p", 1),
            stream=True,
        )
        reasoning = merged_kw.get("reasoning_effort")
        if reasoning is not None:
            kwargs["reasoning_effort"] = reasoning
        if response_format is not None:
            kwargs["response_format"] = {"type": "json_object"}

        # --- timed section: only the streaming API call ---
        t0 = time.perf_counter()
        stream = groq_client.chat.completions.create(**kwargs)
        ttft_ms: Optional[float] = None
        chunks: List[str] = []
        for chunk in stream:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta.content
            if delta:
                chunks.append(delta)
        e2e_ms = (time.perf_counter() - t0) * 1000

        content = "".join(chunks)
        if not content:
            raise ValueError("Groq returned no content")
        return {"content": content, "ttft_ms": ttft_ms or e2e_ms, "e2e_ms": e2e_ms}

    if provider == "fireworks":
        api_key = load_env_value("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("FIREWORKS_API_KEY is required")

        fw_client = OpenAI(api_key=api_key, base_url="https://api.fireworks.ai/inference/v1")

        merged_kw = client_kwargs or {}
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 0.6),
            max_tokens=merged_kw.get("max_tokens", 4000),
            top_p=merged_kw.get("top_p", 1),
            presence_penalty=merged_kw.get("presence_penalty", 0),
            frequency_penalty=merged_kw.get("frequency_penalty", 0),
            extra_body={"top_k": merged_kw.get("top_k", 40)},
            stream=True,
        )
        if response_format is not None:
            kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        stream = fw_client.chat.completions.create(**kwargs)
        ttft_ms: Optional[float] = None
        content_ttft_ms: Optional[float] = None
        chunks: List[str] = []
        for chunk in stream:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            # Thinking models emit reasoning tokens before content tokens
            text = getattr(delta, "content", None)
            if text:
                if content_ttft_ms is None:
                    content_ttft_ms = (time.perf_counter() - t0) * 1000
                chunks.append(text)
        e2e_ms = (time.perf_counter() - t0) * 1000

        content = "".join(chunks)
        if not content:
            raise ValueError("Fireworks returned no content")
        return {"content": content, "ttft_ms": content_ttft_ms or ttft_ms or e2e_ms, "e2e_ms": e2e_ms}

    # Non-streaming fallback for other providers
    client = get_llm_client(provider, **(client_kwargs or {}))
    t0 = time.perf_counter()
    content = client.generate(messages=messages, model=model, response_format=response_format)
    e2e_ms = (time.perf_counter() - t0) * 1000
    return {"content": content, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}


@_retry_on_rate_limit
def call_gate_llm(
    messages: List[Dict],
    provider: str,
    model: str,
    tools: Optional[List[Dict]] = None,
    client_kwargs: Optional[Dict] = None,
    tool_choice: str = "auto",
) -> Dict[str, Any]:
    """Call LLM for gate experiment, with optional tool support.

    Returns {
        "tool_calls": List[Dict],   # [{"name": str, "args": dict}, ...] or []
        "content": str,             # text content (reasoning)
        "ttft_ms": float,
        "e2e_ms": float,
    }
    """
    if provider == "groq":
        from groq import Groq

        api_key = load_env_value("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required")

        groq_client = Groq(api_key=api_key)
        merged_kw = client_kwargs or {}
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 1),
            max_completion_tokens=merged_kw.get("max_completion_tokens", 8192),
            top_p=merged_kw.get("top_p", 1),
            stream=True,
        )
        reasoning = merged_kw.get("reasoning_effort")
        if reasoning is not None:
            kwargs["reasoning_effort"] = reasoning
        kwargs["reasoning_format"] = "parsed"
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        t0 = time.perf_counter()
        stream = groq_client.chat.completions.create(**kwargs)
        ttft_ms: Optional[float] = None
        content_chunks: List[str] = []
        reasoning_chunks: List[str] = []
        tool_calls_accum: Dict[int, Dict] = {}  # index -> {name, args_str}

        for chunk in stream:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            if delta.content:
                content_chunks.append(delta.content)
            if getattr(delta, "reasoning", None):
                reasoning_chunks.append(delta.reasoning)
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_accum:
                        tool_calls_accum[idx] = {"name": "", "args_str": ""}
                    if tc_delta.function.name:
                        tool_calls_accum[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_accum[idx]["args_str"] += tc_delta.function.arguments

        e2e_ms = (time.perf_counter() - t0) * 1000

        parsed_tool_calls = []
        for idx in sorted(tool_calls_accum.keys()):
            tc = tool_calls_accum[idx]
            try:
                args = json.loads(tc["args_str"]) if tc["args_str"] else {}
            except json.JSONDecodeError:
                args = {"_raw": tc["args_str"]}
            parsed_tool_calls.append({"name": tc["name"], "args": args})

        reasoning_text = "".join(reasoning_chunks)
        content_text = "".join(content_chunks)
        combined = f"<thinking>\n{reasoning_text}\n</thinking>\n{content_text}" if reasoning_text else content_text

        return {
            "tool_calls": parsed_tool_calls,
            "content": combined,
            "ttft_ms": ttft_ms or e2e_ms,
            "e2e_ms": e2e_ms,
        }

    if provider in ("fireworks", "fireworks-lite"):
        api_key = load_env_value("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("FIREWORKS_API_KEY is required")

        fw_client = OpenAI(api_key=api_key, base_url="https://api.fireworks.ai/inference/v1")
        merged_kw = client_kwargs or {}

        # Prepend reasoning prefix to system message if specified
        fw_messages = list(messages)
        reasoning_prefix = merged_kw.get("reasoning_prefix")
        if reasoning_prefix:
            for i, msg in enumerate(fw_messages):
                if msg.get("role") == "system":
                    fw_messages[i] = {**msg, "content": f"{reasoning_prefix}\n\n{msg['content']}"}
                    break

        fw_kwargs: dict = dict(
            model=model,
            messages=fw_messages,
            temperature=merged_kw.get("temperature", 0.6),
            max_tokens=merged_kw.get("max_tokens", 4000),
            top_p=merged_kw.get("top_p", 1),
            presence_penalty=merged_kw.get("presence_penalty", 0),
            frequency_penalty=merged_kw.get("frequency_penalty", 0),
            extra_body={
                "top_k": merged_kw.get("top_k", 40),
                **({"thinking_budget": merged_kw["thinking_budget"]} if "thinking_budget" in merged_kw else {}),
            },
            stream=True,
        )
        if tools:
            fw_kwargs["tools"] = tools
            fw_kwargs["tool_choice"] = tool_choice

        t0 = time.perf_counter()
        stream = fw_client.chat.completions.create(**fw_kwargs)
        ttft_ms_fw: Optional[float] = None
        content_chunks_fw: List[str] = []
        tool_calls_accum_fw: Dict[int, Dict] = {}

        for chunk in stream:
            if ttft_ms_fw is None:
                ttft_ms_fw = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                content_chunks_fw.append(delta.content)
            if getattr(delta, "tool_calls", None):
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_accum_fw:
                        tool_calls_accum_fw[idx] = {"name": "", "args_str": ""}
                    if tc_delta.function.name:
                        tool_calls_accum_fw[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_accum_fw[idx]["args_str"] += tc_delta.function.arguments

        e2e_ms = (time.perf_counter() - t0) * 1000

        parsed_tool_calls = []
        for idx in sorted(tool_calls_accum_fw.keys()):
            tc = tool_calls_accum_fw[idx]
            try:
                args = json.loads(tc["args_str"]) if tc["args_str"] else {}
            except json.JSONDecodeError:
                args = {"_raw": tc["args_str"]}
            parsed_tool_calls.append({"name": tc["name"], "args": args})

        return {
            "tool_calls": parsed_tool_calls,
            "content": "".join(content_chunks_fw),
            "ttft_ms": ttft_ms_fw or e2e_ms,
            "e2e_ms": e2e_ms,
        }

    if provider == "mistral":
        api_key = load_env_value("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required")

        mistral_client = OpenAI(api_key=api_key, base_url="https://api.mistral.ai/v1")
        merged_kw = client_kwargs or {}
        m_kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 0.1),
            max_tokens=merged_kw.get("max_tokens", 2048),
            top_p=merged_kw.get("top_p", 1),
            stream=True,
        )
        if tools:
            m_kwargs["tools"] = tools
            m_kwargs["tool_choice"] = tool_choice

        t0 = time.perf_counter()
        stream = mistral_client.chat.completions.create(**m_kwargs)
        ttft_ms_m: Optional[float] = None
        content_chunks_m: List[str] = []
        tool_calls_accum_m: Dict[int, Dict] = {}

        for chunk in stream:
            if ttft_ms_m is None:
                ttft_ms_m = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                content_chunks_m.append(delta.content)
            if getattr(delta, "tool_calls", None):
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_accum_m:
                        tool_calls_accum_m[idx] = {"name": "", "args_str": ""}
                    if tc_delta.function.name:
                        tool_calls_accum_m[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_accum_m[idx]["args_str"] += tc_delta.function.arguments

        e2e_ms = (time.perf_counter() - t0) * 1000

        parsed_tool_calls = []
        for idx in sorted(tool_calls_accum_m.keys()):
            tc = tool_calls_accum_m[idx]
            try:
                args = json.loads(tc["args_str"]) if tc["args_str"] else {}
            except json.JSONDecodeError:
                args = {"_raw": tc["args_str"]}
            parsed_tool_calls.append({"name": tc["name"], "args": args})

        return {
            "tool_calls": parsed_tool_calls,
            "content": "".join(content_chunks_m),
            "ttft_ms": ttft_ms_m or e2e_ms,
            "e2e_ms": e2e_ms,
        }

    if provider == "baseten":
        api_key = load_env_value("BASETEN_API_KEY")
        if not api_key:
            raise ValueError("BASETEN_API_KEY is required")

        bt_client = OpenAI(api_key=api_key, base_url="https://inference.baseten.co/v1")
        merged_kw = client_kwargs or {}
        bt_kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 0.6),
            max_tokens=merged_kw.get("max_tokens", 4000),
            top_p=merged_kw.get("top_p", 1),
            stream=True,
        )
        if tools:
            bt_kwargs["tools"] = tools
            bt_kwargs["tool_choice"] = tool_choice

        t0 = time.perf_counter()
        stream = bt_client.chat.completions.create(**bt_kwargs)
        ttft_ms_bt: Optional[float] = None
        content_chunks_bt: List[str] = []
        tool_calls_accum_bt: Dict[int, Dict] = {}

        for chunk in stream:
            if ttft_ms_bt is None:
                ttft_ms_bt = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                content_chunks_bt.append(delta.content)
            if getattr(delta, "tool_calls", None):
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_calls_accum_bt:
                        tool_calls_accum_bt[idx] = {"name": "", "args_str": ""}
                    if tc_delta.function.name:
                        tool_calls_accum_bt[idx]["name"] = tc_delta.function.name
                    if tc_delta.function.arguments:
                        tool_calls_accum_bt[idx]["args_str"] += tc_delta.function.arguments

        e2e_ms = (time.perf_counter() - t0) * 1000

        parsed_tool_calls = []
        for idx in sorted(tool_calls_accum_bt.keys()):
            tc = tool_calls_accum_bt[idx]
            try:
                args = json.loads(tc["args_str"]) if tc["args_str"] else {}
            except json.JSONDecodeError:
                args = {"_raw": tc["args_str"]}
            parsed_tool_calls.append({"name": tc["name"], "args": args})

        return {
            "tool_calls": parsed_tool_calls,
            "content": "".join(content_chunks_bt),
            "ttft_ms": ttft_ms_bt or e2e_ms,
            "e2e_ms": e2e_ms,
        }

    # Non-streaming fallback (no tool support — text mode only)
    client = get_llm_client(provider, **(client_kwargs or {}))
    t0 = time.perf_counter()
    content = client.generate(messages=messages, model=model)
    e2e_ms = (time.perf_counter() - t0) * 1000
    return {"tool_calls": [], "content": content, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}


@_retry_on_rate_limit
def call_gate_llm_text(
    messages: List[Dict],
    provider: str,
    model: str,
    client_kwargs: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Call LLM for text-only gate experiment (no tool calling).

    Returns {
        "content": str,      # raw text output
        "ttft_ms": float,
        "e2e_ms": float,
    }
    """
    merged_kw = client_kwargs or {}

    if provider == "groq":
        from groq import Groq

        api_key = load_env_value("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is required")

        groq_client = Groq(api_key=api_key)
        kwargs: dict = dict(
            model=model,
            messages=list(messages),
            temperature=merged_kw.get("temperature", 1),
            max_completion_tokens=merged_kw.get("max_completion_tokens", 8192),
            top_p=merged_kw.get("top_p", 1),
            stream=True,
        )
        reasoning = merged_kw.get("reasoning_effort")
        if reasoning is not None:
            kwargs["reasoning_effort"] = reasoning
        kwargs["reasoning_format"] = "parsed"

        t0 = time.perf_counter()
        stream = groq_client.chat.completions.create(**kwargs)
        ttft_ms: Optional[float] = None
        content_chunks: List[str] = []
        reasoning_chunks: List[str] = []

        for chunk in stream:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            delta = chunk.choices[0].delta
            if delta.content:
                content_chunks.append(delta.content)
            if getattr(delta, "reasoning", None):
                reasoning_chunks.append(delta.reasoning)

        e2e_ms = (time.perf_counter() - t0) * 1000
        reasoning_text = "".join(reasoning_chunks)
        content_text = "".join(content_chunks)
        combined = f"<thinking>\n{reasoning_text}\n</thinking>\n{content_text}" if reasoning_text else content_text

        return {"content": combined, "ttft_ms": ttft_ms or e2e_ms, "e2e_ms": e2e_ms}

    # Fireworks, Mistral, Baseten — all use OpenAI-compatible API
    if provider in ("fireworks", "fireworks-lite"):
        api_key = load_env_value("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("FIREWORKS_API_KEY is required")
        base_url = "https://api.fireworks.ai/inference/v1"
        default_temp = 0.6
    elif provider == "mistral":
        api_key = load_env_value("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is required")
        base_url = "https://api.mistral.ai/v1"
        default_temp = 0.1
    elif provider == "baseten":
        api_key = load_env_value("BASETEN_API_KEY")
        if not api_key:
            raise ValueError("BASETEN_API_KEY is required")
        base_url = "https://inference.baseten.co/v1"
        default_temp = 0.6
    else:
        # Non-streaming fallback
        client = get_llm_client(provider, **merged_kw)
        t0 = time.perf_counter()
        content = client.generate(messages=messages, model=model)
        e2e_ms = (time.perf_counter() - t0) * 1000
        return {"content": content, "ttft_ms": e2e_ms, "e2e_ms": e2e_ms}

    oai_client = OpenAI(api_key=api_key, base_url=base_url)

    oai_messages = list(messages)
    # Fireworks reasoning prefix
    if provider in ("fireworks", "fireworks-lite"):
        reasoning_prefix = merged_kw.get("reasoning_prefix")
        if reasoning_prefix:
            for i, msg in enumerate(oai_messages):
                if msg.get("role") == "system":
                    oai_messages[i] = {**msg, "content": f"{reasoning_prefix}\n\n{msg['content']}"}
                    break

    oai_kwargs: dict = dict(
        model=model,
        messages=oai_messages,
        temperature=merged_kw.get("temperature", default_temp),
        max_tokens=merged_kw.get("max_tokens", 4000),
        top_p=merged_kw.get("top_p", 1),
        stream=True,
    )
    # Fireworks extra_body
    if provider in ("fireworks", "fireworks-lite"):
        oai_kwargs["presence_penalty"] = merged_kw.get("presence_penalty", 0)
        oai_kwargs["frequency_penalty"] = merged_kw.get("frequency_penalty", 0)
        oai_kwargs["extra_body"] = {
            "top_k": merged_kw.get("top_k", 40),
            **({"thinking_budget": merged_kw["thinking_budget"]} if "thinking_budget" in merged_kw else {}),
        }

    t0 = time.perf_counter()
    stream = oai_client.chat.completions.create(**oai_kwargs)
    ttft_ms_oai: Optional[float] = None
    content_chunks_oai: List[str] = []

    for chunk in stream:
        if ttft_ms_oai is None:
            ttft_ms_oai = (time.perf_counter() - t0) * 1000
        delta = chunk.choices[0].delta
        if getattr(delta, "content", None):
            content_chunks_oai.append(delta.content)

    e2e_ms = (time.perf_counter() - t0) * 1000
    return {
        "content": "".join(content_chunks_oai),
        "ttft_ms": ttft_ms_oai or e2e_ms,
        "e2e_ms": e2e_ms,
    }


# ---------------------------------------------------------------------------
# Langfuse prompt helpers
# ---------------------------------------------------------------------------

def compile_prompt(
    langfuse_client, prompt_name: str, variables: Dict[str, str],
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Fetch a prompt from Langfuse, compile with variables, return (messages, config).

    Supports both chat prompts (returns list of message dicts) and
    text prompts (returns a string, wrapped as a single user message).
    The config dict comes from prompt.config (may be empty).
    """
    # Try chat type first; fall back to text if it fails or returns a string
    try:
        prompt = _with_rate_limit_backoff(
            lambda: langfuse_client.get_prompt(name=prompt_name, type="chat")
        )
        compiled = prompt.compile(**variables)
        if isinstance(compiled, list):
            return compiled, prompt.config or {}
    except Exception:
        pass

    # Text prompt fallback
    prompt = _with_rate_limit_backoff(
        lambda: langfuse_client.get_prompt(name=prompt_name, type="text")
    )
    compiled = prompt.compile(**variables)
    return [{"role": "user", "content": str(compiled)}], prompt.config or {}


# ---------------------------------------------------------------------------
# New helpers for experiment runner
# ---------------------------------------------------------------------------

def prepare_template_variables(item_input: dict) -> Dict[str, str]:
    """Convert dataset item.input to string-valued template variables.

    Dict/list values are JSON-serialized; everything else is str().
    """
    variables: Dict[str, str] = {}
    for key, value in item_input.items():
        if isinstance(value, (dict, list)):
            variables[key] = json.dumps(value, ensure_ascii=False, indent=2)
        else:
            variables[key] = str(value)
    return variables


def resolve_response_format(prompt_config: dict) -> Optional[dict]:
    """Extract response_format from prompt config if present."""
    rf = prompt_config.get("response_format")
    if rf == "json_object" or rf == {"type": "json_object"}:
        return {"type": "json_object"}
    if isinstance(rf, dict) and rf.get("type"):
        return rf
    # Fall back: if config has a json_schema key, use json_object mode
    if prompt_config.get("json_schema"):
        return {"type": "json_object"}
    return None


def extract_template_variables(prompt_obj) -> set:
    """Extract all {{variable}} names from a Langfuse prompt object.

    Works for both chat prompts (list of message dicts) and text prompts (string).
    Scans the raw prompt content before compilation so composability tags are
    already resolved but {{variables}} are still present.
    """
    variables: set = set()
    raw = prompt_obj.prompt
    if isinstance(raw, list):
        # Chat prompt: list of message dicts
        for msg in raw:
            content = msg.get("content", "")
            if isinstance(content, str):
                variables.update(re.findall(r"\{\{(\w+)\}\}", content))
    elif isinstance(raw, str):
        variables.update(re.findall(r"\{\{(\w+)\}\}", raw))
    return variables


# ---------------------------------------------------------------------------
# Assist experiment helpers
# ---------------------------------------------------------------------------

ASSIST_TRANSCRIPT_WINDOW = 5


def load_state_file(path: Path) -> dict:
    """Load a .state.json file. Returns dict with 'conversation', 'initial_state', 'steps'."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_conversation(base_dir: Path, audio_stem: str) -> Conversation:
    """Load a processed conversation by audio_stem from base_dir/processed_conversations/."""
    conv_dir = base_dir / "processed_conversations"
    candidates = list(conv_dir.glob(f"{audio_stem}.json"))
    if not candidates:
        for f in sorted(conv_dir.glob("*.json")):
            with f.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if raw.get("audio_stem") == audio_stem:
                return Conversation.from_dict(raw.get("conversation", {}))
        raise FileNotFoundError(f"No processed conversation for {audio_stem} in {conv_dir}")
    with candidates[0].open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return Conversation.from_dict(raw.get("conversation", {}))


def load_speaker_map(base_dir: Path) -> dict:
    """Load speaker_map.json from campaign directory."""
    path = base_dir / "speaker_map.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def speaker_label_map(audio_stem: str, speaker_map: dict) -> Dict[int, str]:
    """Map speaker_id -> label ('Sælger' / 'Kunden')."""
    speaker1_is_seller = speaker_map.get(audio_stem)
    if not isinstance(speaker1_is_seller, bool):
        speaker1_is_seller = True
    return {
        1: "Sælger" if speaker1_is_seller else "Kunden",
        2: "Kunden" if speaker1_is_seller else "Sælger",
    }


def format_utterances(
    utterances: List[Utterance],
    start_idx: int,
    end_idx: int,
    labels: Dict[int, str],
) -> str:
    """Format utterances[start_idx:end_idx+1] with speaker labels, merging consecutive same-speaker turns."""
    parts: List[str] = []
    current_speaker: Optional[int] = None
    buffer: List[str] = []

    def flush() -> None:
        nonlocal current_speaker, buffer
        if current_speaker is None or not buffer:
            return
        label = labels.get(current_speaker, f"Speaker {current_speaker}")
        parts.append(f"{label}:\n\n{' '.join(buffer)}")
        buffer = []

    for i in range(start_idx, min(end_idx + 1, len(utterances))):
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
    return "\n\n".join(parts)


def build_transcript_window(
    utterances: List[Utterance],
    end_idx: int,
    labels: Dict[int, str],
    window: int = ASSIST_TRANSCRIPT_WINDOW,
) -> str:
    """Build a transcript window: the last `window` utterances up to end_idx (inclusive)."""
    start_idx = max(0, end_idx - window + 1)
    return format_utterances(utterances, start_idx, end_idx, labels)


def build_assist_template_variables(
    utterances: List[Utterance],
    current_utt_idx: int,
    state: dict,
    previous_suggestions: List[Tuple[str, Optional[str]]],
    labels: Dict[int, str],
) -> Dict[str, str]:
    """Build the template variables dict for the assist prompt.

    previous_suggestions is a list of (tag, label) tuples.
    Formatted as grouped-by-tag with counts for compact dedup signal.
    """
    transcript = build_transcript_window(utterances, current_utt_idx, labels)

    # Indicate that the seller is currently mid-speech
    seller_label = next((v for v in labels.values() if v == "Sælger"), "Sælger")
    transcript += f"\n\n{seller_label}: Taler i øjeblikket..."

    state_str = json.dumps(state, ensure_ascii=False, indent=2)
    suggestions_str = format_previous_suggestions(previous_suggestions)
    return {
        "new_transcript": transcript,
        "transcript": transcript,
        "state": state_str,
        "previous_suggestions": suggestions_str,
    }


def format_previous_suggestions(suggestions: List[Tuple[str, Optional[str]]], last_n: int = 3) -> str:
    """Format previous suggestions as the last N tag|label pairs.

    Only shows the most recent suggestions to avoid priming the model
    with a long list of labels that anchors it toward similar content.

    Input: list of (tag, label) tuples (chronological order).
    Output: last N entries as tag|label, e.g.:
        objection|Kort tidshorisont
        price|CUB-rabat
        close|Kunden er klar
    """
    if not suggestions:
        return ""
    recent = suggestions[-last_n:]
    lines = []
    for tag, label in recent:
        tag_key = tag or "unknown"
        label_str = label or "(ingen label)"
        lines.append(f"{tag_key}|{label_str}")
    return "\n".join(lines)


def parse_assist_response(raw: str) -> Tuple[str, Optional[str], Optional[str], str, str]:
    """Parse an assist prompt response.

    Returns (decision, tag, label, body, reasoning):
    - decision: "show" or "skip"
    - tag: the tag string (e.g. "objection") if show, else None
    - label: the label string (e.g. "Brændt før") if show, else None
    - body: the response text after the first line (empty string for skip)
    - reasoning: content of <reasoning> block if present, else empty string

    Supports three output formats:
    1. <reasoning>...</reasoning><output>signal\nbody</output>  — new structured format
    2. <think>...</think>signal\nbody                           — DeepSeek-style thinking
    3. signal\nbody                                             — plain format
    """
    # Extract reasoning block if present
    reasoning = ""
    reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", raw, flags=re.DOTALL)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()

    # If <output> block present, parse signal+body from its contents
    output_match = re.search(r"<output>(.*?)</output>", raw, flags=re.DOTALL)
    if output_match:
        text = output_match.group(1).strip()
    else:
        # Fallback: strip <think> tags and use full response
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    lines = text.split("\n", 1)
    first_line = lines[0].strip()

    if first_line.lower() == "skip":
        return "skip", None, None, "", reasoning

    # Match show|tag or show|tag|label
    match = re.match(r"show\|(\w+)(?:\|(.+))?", first_line, re.IGNORECASE)
    if match:
        tag = match.group(1).lower()
        label = match.group(2).strip() if match.group(2) else None
        body = lines[1].strip() if len(lines) > 1 else ""
        return "show", tag, label, body, reasoning

    warn(f"Badly formatted response — no show/skip on first line: '{first_line[:60]}' — falling back to skip")
    return "skip", None, None, "", reasoning


def discover_state_files(search_dir: Path) -> List[Path]:
    """Find all .state.json files under search_dir recursively."""
    return sorted(search_dir.rglob("*.state.json"))


def infer_campaign_dir(state_path: Path) -> Path:
    """Infer the campaign base directory from a .state.json path."""
    candidate = state_path.parent.parent
    if (candidate / "processed_conversations").exists():
        return candidate
    candidate = state_path.parent
    if (candidate / "processed_conversations").exists():
        return candidate
    raise FileNotFoundError(
        f"Cannot find processed_conversations/ relative to {state_path}. "
        f"Expected structure: customer_data/<firm>/<campaign>/state_experiments/<file>.state.json"
    )


def _is_v15_state(state: dict) -> bool:
    """Detect v15 state structure (has 'phases' list and 'current_phase')."""
    return isinstance(state.get("phases"), list) and "current_phase" in state


def _fmt_state_v15(state: dict) -> str:
    """Format v15 state (phases, current_phase, customer_identity, approach_note)."""
    parts: List[str] = []

    # Current phase
    parts.append(f"  current_phase: {state.get('current_phase', '?')}")

    # Phases (with notes)
    phases = state.get("phases", [])
    if phases:
        parts.append(f"  phases:")
        for p in phases:
            phase_name = p.get("phase", "?")
            notes = p.get("notes", [])
            if notes:
                # notes can be strings or {key, value} dicts
                note_strs = []
                for n in notes:
                    if isinstance(n, dict):
                        note_strs.append(f"{n.get('key', '?')}: {n.get('value', '?')}")
                    else:
                        note_strs.append(str(n))
                parts.append(f"    - {phase_name} ({len(notes)} notes)")
                for ns in note_strs:
                    preview = (ns[:70] + "...") if len(ns) > 70 else ns
                    parts.append(f"        {preview}")
            else:
                parts.append(f"    - {phase_name} (0 notes)")
    else:
        parts.append(f"  phases: []")

    # Customer identity
    ci = state.get("customer_identity")
    if ci:
        disc = f"{ci.get('disc_primary', '?')}/{ci.get('disc_secondary', '?')}"
        parts.append(f"  customer_identity:")
        parts.append(f"    disc: {disc}")
        style = ci.get("communication_style", "")
        if style:
            preview = (style[:70] + "...") if len(style) > 70 else style
            parts.append(f"    communication_style: {preview}")
        rstyle = ci.get("resistance_style", "")
        if rstyle:
            preview = (rstyle[:70] + "...") if len(rstyle) > 70 else rstyle
            parts.append(f"    resistance_style: {preview}")
    else:
        parts.append("  customer_identity: null")

    # Approach note
    approach = state.get("approach_note")
    if approach:
        preview = (approach[:80] + "...") if len(approach) > 80 else approach
        parts.append(f"  approach_note: {preview}")
    else:
        parts.append("  approach_note: null")

    # Objections
    objs = state.get("objections", [])
    if objs:
        parts.append(f"  objections:")
        for o in objs:
            status = o.get("status", "?")
            concern = o.get("concern", "")
            concern_preview = f" — {concern[:50]}..." if len(concern) > 50 else (f" — {concern}" if concern else "")
            parts.append(f"    - {o.get('id', '?')} [{o.get('type', '?')}, {status}]{concern_preview}")
    else:
        parts.append("  objections: []")

    # Provider knowledge
    pk = state.get("provider_knowledge")
    if pk:
        parts.append(f"  provider_knowledge: {pk.get('provider_name', '?')}")
    else:
        parts.append("  provider_knowledge: null")

    return "\n".join(parts)


def _fmt_state_legacy(state: dict) -> str:
    """Format legacy state (v9-v14: phase, customer_profile, current_phase_notes, etc.)."""
    parts: List[str] = []

    parts.append(f"  phase: {state.get('phase', '?')}")

    # Current phase notes
    notes = state.get("current_phase_notes", [])
    if notes:
        parts.append(f"  current_phase_notes:")
        for n in notes:
            parts.append(f"    - {n}")
    else:
        parts.append(f"  current_phase_notes: []")

    # Phase history
    history = state.get("phase_history", [])
    if history:
        parts.append(f"  phase_history:")
        for h in history:
            summary = h.get("summary", "")
            summary_preview = f" — {summary[:60]}..." if len(summary) > 60 else (f" — {summary}" if summary else "")
            note_count = len(h.get("notes", []))
            parts.append(f"    - {h.get('phase', '?')} ({note_count} notes{summary_preview})")
    else:
        parts.append(f"  phase_history: []")

    # Customer profile
    cp = state.get("customer_profile")
    if cp:
        disc = f"{cp.get('disc_primary', '?')}/{cp.get('disc_secondary', '?')}"
        parts.append(f"  customer_profile:")
        parts.append(f"    disc: {disc}")
        style = cp.get("communication_style", "")
        if style:
            preview = (style[:70] + "...") if len(style) > 70 else style
            parts.append(f"    communication_style: {preview}")
        driver = cp.get("decision_driver", "")
        if driver:
            preview = (driver[:70] + "...") if len(driver) > 70 else driver
            parts.append(f"    decision_driver: {preview}")
        note = cp.get("approach_note", "")
        if note:
            preview = (note[:70] + "...") if len(note) > 70 else note
            parts.append(f"    approach_note: {preview}")
    else:
        parts.append("  customer_profile: null")

    # Customer facts
    facts = state.get("customer_facts", [])
    if facts:
        fact_strs = [f"{f.get('key', '?')}: {f.get('value', '?')}" for f in facts]
        parts.append(f"  customer_facts: [{', '.join(fact_strs)}]")
    else:
        parts.append("  customer_facts: []")

    # Objections
    objs = state.get("objections", [])
    if objs:
        parts.append(f"  objections:")
        for o in objs:
            strength = o.get("strength", o.get("status", "?"))
            concern = o.get("concern", "")
            concern_preview = f" — {concern[:50]}..." if len(concern) > 50 else (f" — {concern}" if concern else "")
            parts.append(f"    - {o.get('id', '?')} [{o.get('type', '?')}, {strength}]{concern_preview}")
    else:
        parts.append("  objections: []")

    # Pain points
    pains = state.get("pain_points", [])
    if pains:
        parts.append(f"  pain_points:")
        for p in pains:
            desc = p.get("description", "")
            desc_preview = f" — {desc[:50]}..." if len(desc) > 50 else (f" — {desc}" if desc else "")
            parts.append(f"    - {p.get('id', '?')} [{p.get('severity', '?')}]{desc_preview}")
    else:
        parts.append("  pain_points: []")

    # Value props delivered
    vps = state.get("value_props_delivered", [])
    if vps:
        vp_strs = [f"{v.get('id', '?')} ({v.get('customer_reaction', '?')})" for v in vps]
        parts.append(f"  value_props_delivered: [{', '.join(vp_strs)}]")
    else:
        parts.append("  value_props_delivered: []")

    # Commitments
    commits = state.get("commitments", [])
    if commits:
        commit_strs = [f"{c.get('statement', '?')[:40]} [{c.get('strength', '?')}]" for c in commits]
        parts.append(f"  commitments: [{', '.join(commit_strs)}]")
    else:
        parts.append("  commitments: []")

    # Provider knowledge
    pk = state.get("provider_knowledge")
    if pk:
        parts.append(f"  provider_knowledge: {pk.get('name', pk.get('provider_name', '?'))}")
    else:
        parts.append("  provider_knowledge: null")

    return "\n".join(parts)


def fmt_assist_state_summary(state: dict) -> str:
    """Format a compact state summary for the assist log. Supports v15 and legacy formats."""
    if _is_v15_state(state):
        return _fmt_state_v15(state)
    return _fmt_state_legacy(state)


def fmt_assist_suggestions_list(suggestions: List[Tuple[str, Optional[str], str]]) -> str:
    """Format the running previous_suggestions list grouped by tag.

    Each entry is (tag, label, body_preview). Shows grouped format matching
    what the model sees via format_previous_suggestions.
    """
    if not suggestions:
        return "(none)"
    # Group by tag (preserving first-appearance order)
    from collections import OrderedDict
    grouped: OrderedDict[str, List[Tuple[Optional[str], str]]] = OrderedDict()
    for tag, label, body in suggestions:
        if tag not in grouped:
            grouped[tag] = []
        grouped[tag].append((label, body))
    lines = []
    total = len(suggestions)
    lines.append(f"Total: {total}")
    for tag_key, entries in grouped.items():
        count = len(entries)
        label_strs = [lbl for lbl, _ in entries if lbl]
        lines.append(f"  {tag_key} ({count}): {', '.join(label_strs)}")
    return "\n".join(lines)


def fmt_assist_file_header(
    prompt_name: str,
    prompt_version: int,
    model_label: str,
    conversation: str,
    state_source: str,
    num_steps: int,
    run_name: str,
) -> str:
    return (
        f"{_RULE}\n"
        f"  ASSIST EXPERIMENT LOG\n"
        f"{_RULE}\n"
        f"  Prompt:       {prompt_name} (v{prompt_version})\n"
        f"  Model:        {model_label}\n"
        f"  Conversation: {conversation}\n"
        f"  State source: {state_source}\n"
        f"  Steps:        {num_steps}\n"
        f"  Run:          {run_name}\n"
        f"{_RULE}\n"
    )


def _indent_transcript_txt(transcript: str) -> str:
    """Re-indent transcript so text lines are indented under speaker labels.

    Input format (from format_utterances):
        Sælger:\n\nText here\n\nKunden:\n\nText here
    Output format (state patcher style):
        Sælger:\n  Text here\n\nKunden:\n  Text here
    """
    lines = transcript.split("\n")
    result: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            # Keep blank lines between speaker blocks but skip double-blanks
            if result and result[-1] != "":
                result.append("")
            continue
        if stripped.endswith(":") and len(stripped) < 30:
            # Speaker label
            result.append(stripped)
        else:
            # Text content — indent under speaker
            result.append(f"  {stripped}")
    return "\n".join(result)


def _box(title: str, content_lines: List[str]) -> str:
    """Format content with box-drawing characters, matching state patcher style."""
    lines = [f"    \u256d\u2500 {title}"]
    for line in content_lines:
        lines.append(f"    \u2502  {line}")
    lines.append("    \u2570\u2500")
    return "\n".join(lines)


def fmt_assist_step_block(
    step_num: int,
    total_steps: int,
    prev_utt_idx: int,
    curr_utt_idx: int,
    phase: str,
    ttft_ms: float,
    e2e_ms: float,
    transcript: str,
    state_summary: str,
    decision: str,
    tag: Optional[str],
    label: Optional[str],
    body: str,
    suggestions_display: str,
    reasoning: str = "",
) -> str:
    label_part = f"|{label}" if label else ""
    decision_line = f"show|{tag}{label_part}" if decision == "show" else "skip"

    # Format transcript with indentation
    indented_transcript = _indent_transcript_txt(transcript)

    # Build reasoning box (optional)
    reasoning_section = ""
    if reasoning:
        reasoning_lines = reasoning.strip().split("\n")
        reasoning_section = _box("Reasoning", [l.strip() for l in reasoning_lines]) + "\n\n"

    # Build state box
    state_lines = state_summary.strip().split("\n")
    state_box = _box(f"State (phase: {phase})", [l.strip() for l in state_lines])

    # Build decision box
    decision_content = [decision_line]
    if decision == "show" and body:
        for line in body.split("\n"):
            decision_content.append(f"  {line}")
    decision_box = _box("Decision", decision_content)

    # Build suggestions box
    if suggestions_display and suggestions_display != "(none)":
        sugg_count = len(suggestions_display.splitlines())
        sugg_lines = suggestions_display.strip().split("\n")
        suggestions_box = _box(f"Previous Suggestions ({sugg_count})", sugg_lines)
    else:
        suggestions_box = _box("Previous Suggestions (0)", ["(none)"])

    return (
        f"\n\n[Step {step_num}/{total_steps} \u00b7 Utterances {prev_utt_idx}\u2013{curr_utt_idx}"
        f" \u00b7 {ttft_ms:.0f}ms TTFT \u00b7 {e2e_ms:.0f}ms E2E]\n\n"
        f"{indented_transcript}\n\n"
        f"{reasoning_section}"
        f"{state_box}\n\n"
        f"{decision_box}\n\n"
        f"{suggestions_box}\n"
    )


def fmt_assist_footer(
    total_steps: int,
    shown: int,
    skipped: int,
    avg_ttft: float,
    avg_e2e: float,
    tag_counts: Dict[str, int],
) -> str:
    tag_str = ", ".join(f"{t}={c}" for t, c in sorted(tag_counts.items())) if tag_counts else "(none)"
    show_pct = int(100 * shown / total_steps) if total_steps else 0
    skip_pct = int(100 * skipped / total_steps) if total_steps else 0
    return (
        f"\n{_RULE}\n"
        f"  SUMMARY\n"
        f"{_RULE}\n"
        f"  Steps:        {total_steps}\n"
        f"  Shown:        {shown} ({show_pct}%)\n"
        f"  Skipped:      {skipped} ({skip_pct}%)\n"
        f"  Avg TTFT:     {avg_ttft:.0f}ms\n"
        f"  Avg E2E:      {avg_e2e:.0f}ms\n"
        f"  Tags:         {tag_str}\n"
        f"{_RULE}\n"
    )


# ---------------------------------------------------------------------------
# Local transcript experiment helpers
# ---------------------------------------------------------------------------

LOCAL_CONTEXT_WINDOW = 5


def get_customer_speaker_id(audio_stem: str, speaker_map: dict) -> int:
    """Return the speaker_id for the customer."""
    speaker1_is_seller = speaker_map.get(audio_stem)
    if not isinstance(speaker1_is_seller, bool):
        speaker1_is_seller = True
    return 2 if speaker1_is_seller else 1


def compute_customer_utterance_indices(
    utterances: List[Utterance],
    customer_speaker_id: int,
) -> List[int]:
    """Compute indices where the customer speaks."""
    return [i for i, u in enumerate(utterances) if u.speaker_id == customer_speaker_id]


def load_all_processed_conversations(base_dir: Path) -> List[Tuple[str, str, Conversation]]:
    """Load all processed conversations from a campaign directory.

    Returns list of (audio_name, audio_stem, conversation).
    """
    conv_dir = base_dir / "processed_conversations"
    if not conv_dir.exists():
        return []
    results = []
    for f in sorted(conv_dir.glob("*.json")):
        with f.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        audio_name = raw.get("audio_name", f.stem)
        audio_stem = raw.get("audio_stem", audio_name.rsplit(".", 1)[0] if "." in audio_name else audio_name)
        conv = Conversation.from_dict(raw.get("conversation", {}))
        results.append((audio_name, audio_stem, conv))
    return results


def load_campaign_context(base_dir: Path) -> str:
    """Load campaign context from campaign_info/ directory if it exists."""
    info_dir = base_dir / "campaign_info"
    if not info_dir.exists():
        return ""
    parts = []
    for f in sorted(info_dir.iterdir()):
        if f.is_file() and f.suffix in (".txt", ".md"):
            parts.append(f.read_text(encoding="utf-8").strip())
    return "\n\n".join(parts)


def build_old_new_transcript(
    utterances: List[Utterance],
    new_start_idx: int,
    new_end_idx: int,
    labels: Dict[int, str],
) -> Tuple[str, str]:
    """Build old_transcript (context) and new_transcript from utterance indices.

    Returns (old_transcript, new_transcript).
    """
    ctx_start = max(0, new_start_idx - LOCAL_CONTEXT_WINDOW)
    ctx_end = new_start_idx - 1

    old_transcript = ""
    if ctx_start <= ctx_end:
        old_transcript = format_utterances(utterances, ctx_start, ctx_end, labels)

    new_transcript = format_utterances(utterances, new_start_idx, new_end_idx, labels)

    seller_label = next((v for v in labels.values() if v == "Sælger"), "Sælger")
    new_transcript += f"\n\n{seller_label}: Taler i øjeblikket..."

    return old_transcript, new_transcript


def fmt_local_file_header(
    prompt_name: str,
    prompt_version: int,
    model_label: str,
    llm_model: str,
    audio_name: str,
    run_name: str,
    thinking: Optional[str] = None,
) -> str:
    parts = [
        f"{_RULE}\n",
        f"  LOCAL EXPERIMENT LOG\n",
        f"{_RULE}\n",
        f"  Prompt:       {prompt_name} (v{prompt_version})\n",
        f"  Model:        {model_label} ({llm_model})\n",
    ]
    if thinking:
        parts.append(f"  Thinking:     {thinking}\n")
    parts.extend([
        f"  Conversation: {audio_name}\n",
        f"  Run:          {run_name}\n",
        f"{_RULE}\n",
    ])
    return "".join(parts)


def _format_response_box(raw: str) -> str:
    """Format the LLM response with box-drawing characters.

    Attempts to parse as JSON for pretty-printing; falls back to raw text.
    """
    display = raw.strip()
    display = re.sub(r"^```(?:json)?\s*\n?", "", display)
    display = re.sub(r"\n?```\s*$", "", display)

    thinking: Optional[str] = None
    think_match = re.search(r"<think>(.*?)</think>", display, flags=re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
    display = re.sub(r"<think>.*?</think>", "", display, flags=re.DOTALL).strip()

    try:
        parsed = json.loads(display)
        display = json.dumps(parsed, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, ValueError):
        pass

    lines: List[str] = []

    if thinking:
        lines.append("    \u256d\u2500 Reasoning")
        for line in thinking.splitlines():
            lines.append(f"    \u2502  {line}")
        lines.append("    \u2570\u2500")
        lines.append("")

    lines.append("    \u256d\u2500 Response")
    for line in display.splitlines():
        lines.append(f"    \u2502  {line}")
    lines.append("    \u2570\u2500")

    return "\n".join(lines)


def fmt_local_step_block(
    step: int,
    ctx_start: int,
    ctx_end: int,
    new_start: int,
    new_end: int,
    ttft_ms: float,
    e2e_ms: float,
    utterances: List[Any],
    labels: Dict[int, str],
    raw_response: str,
) -> str:
    """Format one step for the local experiment TXT log."""
    parts: List[str] = []
    parts.append(
        f"\n\n[Step {step} \u00b7 Utterances {new_start}\u2013{new_end}"
        f" \u00b7 {ttft_ms:.0f}ms TTFT \u00b7 {e2e_ms:.0f}ms E2E]\n\n"
    )

    # Old transcript (context)
    if ctx_start <= ctx_end and ctx_start >= 0:
        old = _indent_transcript_txt(format_utterances(utterances, ctx_start, ctx_end, labels))
        if old.strip():
            parts.append(f"\u2500\u2500 Old Transcript (context) \u2500\u2500\n{old}\n\n")

    # New transcript
    new = _indent_transcript_txt(format_utterances(utterances, new_start, new_end, labels))
    parts.append(f"\u2500\u2500 New Transcript \u2500\u2500\n{new}\n\n")

    # Response
    parts.append(_format_response_box(raw_response) + "\n")

    return "".join(parts)


# ---------------------------------------------------------------------------
# Input collection helpers (for config persistence)
# ---------------------------------------------------------------------------

def _collect_dataset_inputs() -> Dict[str, Any]:
    """Collect inputs for dataset experiment mode."""
    prompt_name = prompt_string("Prompt name (from Langfuse)")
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

    dataset_name = prompt_string("Dataset name (from Langfuse)")
    if not dataset_name:
        error("Dataset name is required.")
        sys.exit(1)

    return {
        "experiment_mode": 0,
        "prompt_name": prompt_name,
        "model_choice": model_choice,
        "dataset_name": dataset_name,
    }


def _collect_assist_inputs() -> Dict[str, Any]:
    """Collect inputs for assist experiment mode."""
    prompt_name = prompt_string("Assist prompt name (from Langfuse)", default="elg_b2c_objection_assist")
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

    return {
        "experiment_mode": 1,
        "prompt_name": prompt_name,
        "model_choice": model_choice,
    }


def _collect_local_inputs() -> Dict[str, Any]:
    """Collect inputs for local transcript experiment mode."""
    prompt_name = prompt_string("Prompt name (from Langfuse)")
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

    campaign_path = prompt_string(
        "Campaign path (relative to customer_data/)",
        prefix="customer_data/",
    )
    if not campaign_path:
        error("Campaign path is required.")
        sys.exit(1)

    return {
        "experiment_mode": 2,
        "prompt_name": prompt_name,
        "model_choice": model_choice,
        "campaign_path": campaign_path,
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def run_dataset_experiment(cfg: Dict[str, Any]) -> None:
    """Run a dataset-based experiment: prompt + model against Langfuse dataset items."""
    header("Dataset Experiment")

    # Unpack config
    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]
    dataset_name = cfg["dataset_name"]

    selected = AVAILABLE_MODELS[model_choice]
    llm_provider = selected["provider"]
    llm_model = selected["model"]
    llm_client_kwargs = selected.get("client_kwargs", {})
    model_label = selected["label"]
    success(f"Model: {model_label}")

    # Init Langfuse + fetch prompt
    langfuse_client = init_langfuse(push_to_langfuse=True)
    if langfuse_client is None:
        error("Could not initialize Langfuse. Check your .env credentials.")
        sys.exit(1)
    success("Langfuse initialized")

    info(f"Fetching prompt '{prompt_name}'...")
    try:
        prompt_obj = _with_rate_limit_backoff(
            lambda: langfuse_client.get_prompt(name=prompt_name, type="chat")
        )
    except Exception:
        try:
            prompt_obj = _with_rate_limit_backoff(
                lambda: langfuse_client.get_prompt(name=prompt_name, type="text")
            )
        except Exception as exc:
            error(f"Failed to fetch prompt '{prompt_name}': {exc}")
            sys.exit(1)

    prompt_version = prompt_obj.version
    prompt_config = prompt_obj.config or {}
    prompt_variables = extract_template_variables(prompt_obj)
    success(f"Prompt '{prompt_name}' v{prompt_version}")
    if prompt_variables:
        info(f"Prompt template variables: {', '.join(sorted(prompt_variables))}")

    # Resolve response_format from prompt config
    response_format = resolve_response_format(prompt_config)
    if response_format:
        info(f"Response format: {response_format.get('type', 'unknown')}")

    # 5. Run name
    # Build label-safe model name (e.g. "gemini-3-flash")
    model_slug = model_label.lower().replace(" ", "-").replace("(", "").replace(")", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_run = f"{model_slug}_{prompt_name}_v{prompt_version}_{timestamp}"
    run_name = prompt_string("Run name", default=default_run)

    # 6. Fetch dataset
    info(f"Fetching dataset '{dataset_name}'...")
    try:
        dataset = _with_rate_limit_backoff(
            lambda: langfuse_client.get_dataset(name=dataset_name)
        )
    except Exception as exc:
        error(f"Failed to fetch dataset '{dataset_name}': {exc}")
        sys.exit(1)

    items = dataset.items
    if not items:
        error("No items found in dataset.")
        sys.exit(1)
    success(f"Found {len(items)} dataset items")

    # 6b. Compare prompt template variables with dataset item keys
    dataset_keys = set(items[0].input.keys()) if items[0].input else set()
    matched_vars = prompt_variables & dataset_keys
    missing_vars = prompt_variables - dataset_keys  # prompt expects but dataset lacks
    extra_keys = dataset_keys - prompt_variables     # dataset has but prompt ignores

    default_variables: Dict[str, str] = {}

    if missing_vars or extra_keys:
        header("Variable Mapping")
        if matched_vars:
            print(f"  {C.GREEN}Matched:{C.RESET}  {', '.join(sorted(matched_vars))}")
        if missing_vars:
            print(f"  {C.YELLOW}Missing:{C.RESET}  {', '.join(sorted(missing_vars))}")
            print(f"           (prompt expects these but dataset items don't have them)")
        if extra_keys:
            print(f"  {C.DIM}Unused:{C.RESET}   {', '.join(sorted(extra_keys))}")
            print(f"           (dataset items have these but prompt doesn't use them)")
        print()

        if missing_vars:
            warn("Missing variables will be sent as empty strings unless you provide defaults.")
            for var in sorted(missing_vars):
                default_val = prompt_string(f"Default for '{var}'", default="")
                default_variables[var] = default_val
            print()

    # 7. Summary + confirm
    header("Experiment Summary")
    print(f"  Prompt:       {C.CYAN}{prompt_name}{C.RESET} (v{prompt_version})")
    print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
    print(f"  Dataset:      {C.CYAN}{dataset_name}{C.RESET} ({len(items)} items)")
    print(f"  Run name:     {C.CYAN}{run_name}{C.RESET}")
    if response_format:
        print(f"  Resp. format: {C.CYAN}{response_format.get('type', 'unknown')}{C.RESET}")
    if default_variables:
        print(f"  Defaults:     {C.YELLOW}{len(default_variables)} variable(s){C.RESET}")
        for k, v in default_variables.items():
            display = v[:60] + "..." if len(v) > 60 else v
            display = display if display else "(empty)"
            print(f"                  {k} = {C.DIM}{display}{C.RESET}")
    if extra_keys:
        print(f"  Unused keys:  {C.DIM}{', '.join(sorted(extra_keys))}{C.RESET}")
    print()

    save_last_config(_SCRIPT_NAME, cfg)

    if not prompt_confirm("Proceed?"):
        info("Aborted.")
        sys.exit(0)

    # 7b. Save results locally?
    save_local = prompt_confirm("Save results locally?")
    local_file = None
    if save_local:
        experiments_dir = _PROJECT_ROOT / "experiments" / prompt_name
        experiments_dir.mkdir(parents=True, exist_ok=True)
        local_path = experiments_dir / f"{run_name}.txt"
        local_file = open(local_path, "w", encoding="utf-8")
        local_file.write(fmt_file_header(
            dataset_name=dataset_name,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            model_label=model_label,
            llm_model=llm_model,
            num_items=len(items),
            run_name=run_name,
        ))
        local_file.flush()
        success(f"Saving results to {local_path}")

    # 8. Run experiment
    header("Running Experiment")

    completed = 0
    failed = 0
    total_ttft_ms = 0.0
    total_e2e_ms = 0.0

    for idx, item in enumerate(items):
        info(f"Item {idx + 1}/{len(items)}")

        try:
            variables = prepare_template_variables(item.input)
            variables.update(default_variables)  # fill in missing prompt variables
            messages, _ = compile_prompt(langfuse_client, prompt_name, variables)
        except Exception as exc:
            error(f"  Failed to compile prompt: {exc}")
            failed += 1
            if local_file:
                local_file.write(fmt_item_error(
                    idx=idx + 1, total=len(items),
                    item_input=item.input, err=f"Prompt compile: {exc}",
                ))
                local_file.flush()
            progress(idx + 1, len(items))
            continue

        try:
            with item.run(
                run_name=run_name,
                run_metadata={"model": llm_model, "provider": llm_provider},
            ) as root_span:
                try:
                    llm_result = call_llm(
                        messages,
                        provider=llm_provider,
                        model=llm_model,
                        client_kwargs=llm_client_kwargs,
                        response_format=response_format,
                    )
                    content = llm_result["content"]
                    ttft_ms = llm_result["ttft_ms"]
                    e2e_ms = llm_result["e2e_ms"]

                    root_span.update_trace(
                        input=item.input,
                        output=content,
                    )

                    total_ttft_ms += ttft_ms
                    total_e2e_ms += e2e_ms
                    completed += 1

                    print(f"  {C.DIM}TTFT: {ttft_ms:.0f}ms | E2E: {e2e_ms:.0f}ms | "
                          f"Output: {content[:80]}{'...' if len(content) > 80 else ''}{C.RESET}")

                    if local_file:
                        local_file.write(fmt_item_block(
                            idx=idx + 1, total=len(items),
                            ttft_ms=ttft_ms, e2e_ms=e2e_ms,
                            item_input=item.input, output=content,
                        ))
                        local_file.flush()

                except Exception as exc:
                    error(f"  LLM call failed: {exc}")
                    root_span.update_trace(
                        input=item.input,
                        output=None,
                        metadata={"error": str(exc)},
                    )
                    failed += 1
                    if local_file:
                        local_file.write(fmt_item_error(
                            idx=idx + 1, total=len(items),
                            item_input=item.input, err=str(exc),
                        ))
                        local_file.flush()

        except Exception as exc:
            error(f"  item.run() failed: {exc}")
            failed += 1
            if local_file:
                local_file.write(fmt_item_error(
                    idx=idx + 1, total=len(items),
                    item_input=item.input, err=f"item.run(): {exc}",
                ))
                local_file.flush()

        progress(idx + 1, len(items))

        # Small delay to avoid rate limits
        time.sleep(0.5)

    # Flush all pending data to Langfuse
    info("Flushing data to Langfuse...")
    langfuse_client.flush()

    # 9. Summary
    avg_ttft = (total_ttft_ms / completed) if completed else 0.0
    avg_e2e = (total_e2e_ms / completed) if completed else 0.0

    if local_file:
        local_file.write(fmt_footer(
            completed=completed, failed=failed,
            total=len(items), avg_ttft=avg_ttft, avg_e2e=avg_e2e,
        ))
        local_file.close()
        success(f"Results saved to {local_file.name}")

    header("Experiment Complete")
    print(f"  Completed:    {C.GREEN}{completed}{C.RESET}")
    print(f"  Failed:       {C.RED}{failed}{C.RESET}")
    if completed > 0:
        print(f"  Avg TTFT:     {avg_ttft:.0f}ms")
        print(f"  Avg E2E:      {avg_e2e:.0f}ms")
    print(f"  Run name:     {C.CYAN}{run_name}{C.RESET}")
    print()

    success("Done! Check Langfuse experiments UI for results.")


# ---------------------------------------------------------------------------
# Assist experiment mode
# ---------------------------------------------------------------------------

def run_single_assist(
    langfuse_client,
    prompt_name: str,
    prompt_version: int,
    llm_provider: str,
    llm_model: str,
    llm_client_kwargs: Dict[str, Any],
    model_label: str,
    state_path: Path,
    run_name: str,
) -> Dict[str, Any]:
    """Run a single assist experiment against one state file.

    Returns a summary dict with keys: steps, shown, skipped, failed, avg_ttft, avg_e2e, tag_counts, local_path.
    """
    # Load state data
    state_data = load_state_file(state_path)
    audio_ref = state_data.get("conversation", "unknown")
    audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref
    initial_state = state_data.get("initial_state", {})
    steps = state_data.get("steps", [])
    if not steps:
        error(f"State file {state_path.name} has no steps, skipping.")
        return {"steps": 0, "shown": 0, "skipped": 0, "failed": 0, "avg_ttft": 0, "avg_e2e": 0, "tag_counts": {}, "local_path": None}

    # Load conversation
    campaign_dir = infer_campaign_dir(state_path)
    conversation = load_conversation(campaign_dir, audio_stem)
    utterances = conversation.utterances

    # Speaker labels
    speaker_map = load_speaker_map(campaign_dir)
    labels = speaker_label_map(audio_stem, speaker_map)

    info(f"Conversation: {audio_ref} ({len(utterances)} utterances, {len(steps)} steps)")

    # Open local file
    experiments_dir = _PROJECT_ROOT / "experiments" / prompt_name
    experiments_dir.mkdir(parents=True, exist_ok=True)
    local_path = experiments_dir / f"{run_name}.txt"
    local_file = open(local_path, "w", encoding="utf-8")
    local_file.write(fmt_assist_file_header(
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        model_label=f"{model_label} ({llm_model})",
        conversation=audio_ref,
        state_source=state_path.name,
        num_steps=len(steps),
        run_name=run_name,
    ))
    local_file.flush()
    success(f"Saving results to {local_path}")

    # Run experiment loop
    previous_suggestions: List[Tuple[str, Optional[str]]] = []
    suggestions_display: List[Tuple[str, Optional[str], str]] = []
    total_ttft_ms = 0.0
    total_e2e_ms = 0.0
    completed = 0
    failed = 0
    shown = 0
    skipped = 0
    tag_counts: Dict[str, int] = {}

    for step_idx, step in enumerate(steps):
        curr_utt_idx = step["utterance_index"]
        if step_idx == 0:
            state = initial_state
        else:
            state = steps[step_idx - 1]["accumulated_state"]

        prev_utt_idx = steps[step_idx - 1]["utterance_index"] if step_idx > 0 else 0
        phase = state.get("current_phase") or state.get("phase") or "?"

        info(f"Step {step_idx + 1}/{len(steps)} · Utterance {prev_utt_idx}→{curr_utt_idx} · Phase: {phase}")

        variables = build_assist_template_variables(
            utterances=utterances,
            current_utt_idx=curr_utt_idx,
            state=state,
            previous_suggestions=previous_suggestions,
            labels=labels,
        )

        # Debug: verify all template variables are populated
        for vn in ("new_transcript", "state", "previous_suggestions"):
            val = variables.get(vn, "")
            preview = val.replace("\n", " ")[:80]
            suffix = "..." if len(val) > 80 else ""
            print(f"  {C.DIM}[debug] {{{{{vn}}}}} ({len(val)} chars): {preview}{suffix}{C.RESET}")

        transcript_display = variables["new_transcript"]
        state_summary = fmt_assist_state_summary(state)

        try:
            messages, _ = compile_prompt(langfuse_client, prompt_name, variables)
        except Exception as exc:
            error(f"  Failed to compile prompt: {exc}")
            failed += 1
            continue

        try:
            result = call_llm(
                messages,
                provider=llm_provider,
                model=llm_model,
                client_kwargs=llm_client_kwargs,
            )
            content = result["content"]
            ttft_ms = result["ttft_ms"]
            e2e_ms = result["e2e_ms"]
            total_ttft_ms += ttft_ms
            total_e2e_ms += e2e_ms
            completed += 1
        except Exception as exc:
            error(f"  LLM call failed: {exc}")
            failed += 1
            continue

        decision, tag, label, body, reasoning = parse_assist_response(content)

        if decision == "show":
            shown += 1
            if tag:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            previous_suggestions.append((tag, label))
            label_display = f"|{label}" if label else ""
            suggestions_display.append((tag or "unknown", label, body))
            print(f"  {C.GREEN}show|{tag}{label_display}{C.RESET} · {C.DIM}{body[:80]}{'...' if len(body) > 80 else ''}{C.RESET}")
        else:
            skipped += 1
            print(f"  {C.DIM}skip{C.RESET}")

        print(f"  {C.DIM}TTFT: {ttft_ms:.0f}ms | E2E: {e2e_ms:.0f}ms{C.RESET}")

        local_file.write(fmt_assist_step_block(
            step_num=step_idx + 1,
            total_steps=len(steps),
            prev_utt_idx=prev_utt_idx,
            curr_utt_idx=curr_utt_idx,
            phase=phase,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            transcript=transcript_display,
            state_summary=state_summary,
            decision=decision,
            tag=tag,
            label=label,
            body=body,
            suggestions_display=fmt_assist_suggestions_list(suggestions_display),
            reasoning=reasoning,
        ))
        local_file.flush()

        time.sleep(0.5)

    # Summary
    avg_ttft = (total_ttft_ms / completed) if completed else 0.0
    avg_e2e = (total_e2e_ms / completed) if completed else 0.0

    local_file.write(fmt_assist_footer(
        total_steps=len(steps),
        shown=shown,
        skipped=skipped,
        avg_ttft=avg_ttft,
        avg_e2e=avg_e2e,
        tag_counts=tag_counts,
    ))
    local_file.close()

    return {
        "steps": len(steps), "shown": shown, "skipped": skipped, "failed": failed,
        "avg_ttft": avg_ttft, "avg_e2e": avg_e2e, "tag_counts": tag_counts, "local_path": str(local_path),
    }


def _parse_max_workers(raw: str, total: int) -> int:
    """Parse a max_workers string from user input.

    Returns the parsed value clamped to [1, total], or `total` on empty/invalid input.
    """
    if not raw.strip():
        return total
    try:
        n = int(raw.strip())
        if n < 1:
            return total
        return min(n, total)
    except ValueError:
        return total


def run_assist_experiment(cfg: Dict[str, Any]) -> None:
    """Run an assist experiment: walk through conversation(s) with pre-computed state."""
    header("Assist Experiment")

    # Unpack config
    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]

    selected = AVAILABLE_MODELS[model_choice]
    llm_provider = selected["provider"]
    llm_model = selected["model"]
    llm_client_kwargs = selected.get("client_kwargs", {})
    model_label = selected["label"]
    success(f"Model: {model_label}")

    # 1. Init Langfuse
    langfuse_client = init_langfuse(push_to_langfuse=True)
    if langfuse_client is None:
        error("Could not initialize Langfuse. Check your .env credentials.")
        sys.exit(1)
    success("Langfuse initialized")

    info(f"Fetching prompt '{prompt_name}'...")
    try:
        prompt_obj = _with_rate_limit_backoff(
            lambda: langfuse_client.get_prompt(name=prompt_name, type="chat")
        )
    except Exception:
        try:
            prompt_obj = _with_rate_limit_backoff(
                lambda: langfuse_client.get_prompt(name=prompt_name, type="text")
            )
        except Exception as exc:
            error(f"Failed to fetch prompt '{prompt_name}': {exc}")
            sys.exit(1)
    prompt_version = prompt_obj.version
    success(f"Prompt '{prompt_name}' v{prompt_version}")

    # Mode selection
    customer_data_dir = _PROJECT_ROOT / "customer_data"
    state_files = discover_state_files(customer_data_dir)
    if not state_files:
        error(f"No .state.json files found under {customer_data_dir}")
        sys.exit(1)

    mode_idx = prompt_choice("Select mode", [
        "Single state file",
        "All state files",
    ])

    model_slug = model_label.lower().replace(" ", "-").replace("(", "").replace(")", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if mode_idx == 0:
        # --- Single state file ---
        state_options = [str(f.relative_to(_PROJECT_ROOT)) for f in state_files]
        state_idx = prompt_choice("Select state file", state_options)
        state_path = state_files[state_idx]
        success(f"State file: {state_path.name}")

        state_data = load_state_file(state_path)
        audio_ref = state_data.get("conversation", "unknown")
        num_steps = len(state_data.get("steps", []))

        default_run = f"{model_slug}_{prompt_name}_v{prompt_version}_{timestamp}"
        run_name = prompt_string("Run name", default=default_run)

        # Summary + confirm
        header("Experiment Summary")
        print(f"  Prompt:       {C.CYAN}{prompt_name}{C.RESET} (v{prompt_version})")
        print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
        print(f"  Conversation: {C.CYAN}{audio_ref}{C.RESET}")
        print(f"  State source: {C.CYAN}{state_path.name}{C.RESET} ({num_steps} steps)")
        print(f"  Run name:     {C.CYAN}{run_name}{C.RESET}")
        print()

        save_last_config(_SCRIPT_NAME, cfg)

        if not prompt_confirm("Proceed?"):
            info("Aborted.")
            sys.exit(0)

        header("Running Experiment")
        result = run_single_assist(
            langfuse_client=langfuse_client,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_client_kwargs=llm_client_kwargs,
            model_label=model_label,
            state_path=state_path,
            run_name=run_name,
        )

        header("Experiment Complete")
        _print_assist_summary(result)

    else:
        # --- All state files ---
        state_options = [str(f.relative_to(_PROJECT_ROOT)) for f in state_files]
        info(f"Found {len(state_files)} state file(s):")
        for opt in state_options:
            print(f"    {C.DIM}{opt}{C.RESET}")

        # Summary + confirm
        header("Experiment Summary")
        print(f"  Prompt:       {C.CYAN}{prompt_name}{C.RESET} (v{prompt_version})")
        print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
        print(f"  State files:  {C.CYAN}{len(state_files)}{C.RESET}")
        print()

        save_last_config(_SCRIPT_NAME, cfg)

        if not prompt_confirm("Proceed?"):
            info("Aborted.")
            sys.exit(0)

        # Ask for parallelism
        default_workers = min(len(state_files), 5)
        workers_raw = prompt_string(
            f"Parallel workers (1–{len(state_files)})",
            default=str(default_workers),
        )
        max_workers = _parse_max_workers(workers_raw, default_workers)
        if max_workers > 1:
            info(f"Running {len(state_files)} conversations with {max_workers} parallel workers")
        else:
            info(f"Running {len(state_files)} conversations sequentially")

        def _run_one(state_path: Path) -> Dict[str, Any]:
            state_data = load_state_file(state_path)
            audio_ref = state_data.get("conversation", "unknown")
            audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref
            run_name = f"{model_slug}_{prompt_name}_v{prompt_version}_{audio_stem}_{timestamp}"
            header(f"Conversation: {state_path.name}")
            result = run_single_assist(
                langfuse_client=langfuse_client,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
                llm_provider=llm_provider,
                llm_model=llm_model,
                llm_client_kwargs=llm_client_kwargs,
                model_label=model_label,
                state_path=state_path,
                run_name=run_name,
            )
            result["state_file"] = state_path.name
            return result

        all_results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_run_one, sf): sf for sf in state_files}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    all_results.append(result)
                    _print_assist_summary(result)
                except Exception as exc:
                    sf = futures[future]
                    error(f"Conversation {sf.name} failed: {exc}")

        # Aggregate summary
        header("All Experiments Complete")
        total_steps = sum(r["steps"] for r in all_results)
        total_shown = sum(r["shown"] for r in all_results)
        total_skipped = sum(r["skipped"] for r in all_results)
        total_failed = sum(r["failed"] for r in all_results)
        completed_results = [r for r in all_results if r["steps"] > 0]
        avg_ttft = sum(r["avg_ttft"] for r in completed_results) / len(completed_results) if completed_results else 0
        avg_e2e = sum(r["avg_e2e"] for r in completed_results) / len(completed_results) if completed_results else 0

        print(f"  Conversations: {C.CYAN}{len(all_results)}{C.RESET}")
        print(f"  Total steps:   {C.CYAN}{total_steps}{C.RESET}")
        print(f"  Total shown:   {C.GREEN}{total_shown}{C.RESET} ({int(100 * total_shown / total_steps) if total_steps else 0}%)")
        print(f"  Total skipped: {C.DIM}{total_skipped}{C.RESET} ({int(100 * total_skipped / total_steps) if total_steps else 0}%)")
        print(f"  Total failed:  {C.RED}{total_failed}{C.RESET}")
        if completed_results:
            print(f"  Avg TTFT:      {C.CYAN}{avg_ttft:.0f}ms{C.RESET}")
            print(f"  Avg E2E:       {C.CYAN}{avg_e2e:.0f}ms{C.RESET}")
        print()
        for r in all_results:
            show_pct = int(100 * r["shown"] / r["steps"]) if r["steps"] else 0
            path_display = r.get("local_path", "?")
            print(f"  {C.DIM}{r.get('state_file', '?')}: {r['shown']}/{r['steps']} shown ({show_pct}%) → {path_display}{C.RESET}")


# ---------------------------------------------------------------------------
# Local transcript experiment mode
# ---------------------------------------------------------------------------

def run_local_experiment(cfg: Dict[str, Any]) -> None:
    """Run a local transcript experiment: prompt + model against local conversations."""
    header("Local Transcript Experiment")

    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]
    campaign_path = cfg["campaign_path"]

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

    # Validate campaign path
    base_dir = (_PROJECT_ROOT / "customer_data" / campaign_path).resolve()
    if not base_dir.exists():
        error(f"Directory not found: {base_dir}")
        sys.exit(1)
    success(f"Using: {base_dir}")

    # Init Langfuse
    langfuse_client = init_langfuse(push_to_langfuse=True)
    if langfuse_client is None:
        error("Could not initialize Langfuse. Check your .env credentials.")
        sys.exit(1)
    success("Langfuse initialized")

    # Set env vars for Langfuse OpenAI wrapper
    for key in ("LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_HOST"):
        val = load_env_value(key)
        if val:
            os.environ.setdefault(key, val)

    # Fetch prompt version
    info(f"Fetching prompt '{prompt_name}'...")
    try:
        prompt_obj = _with_rate_limit_backoff(
            lambda: langfuse_client.get_prompt(name=prompt_name, type="chat")
        )
    except Exception:
        try:
            prompt_obj = _with_rate_limit_backoff(
                lambda: langfuse_client.get_prompt(name=prompt_name, type="text")
            )
        except Exception as exc:
            error(f"Could not fetch prompt '{prompt_name}': {exc}")
            sys.exit(1)
    prompt_version = prompt_obj.version
    success(f"Prompt: {prompt_name} (v{prompt_version})")

    # Load campaign context
    campaign_context = load_campaign_context(base_dir)
    extra_variables: Dict[str, str] = {}
    if campaign_context:
        extra_variables["campaign_context"] = campaign_context
        info(f"Loaded campaign context ({len(campaign_context)} chars)")

    # Load conversations
    smap = load_speaker_map(base_dir)
    convs = load_all_processed_conversations(base_dir)
    if not convs:
        error("No processed conversations found.")
        sys.exit(1)

    # Select conversation
    print(f"\n{C.BOLD}Available conversations:{C.RESET}")
    for i, (audio_name, audio_stem, conv) in enumerate(convs, 1):
        print(f"  {C.CYAN}{i}{C.RESET}) {audio_stem} ({len(conv.utterances)} utterances)")
    print(f"  {C.CYAN}A{C.RESET}) All conversations")
    conv_choice = prompt_string("Select conversation", default="1")

    run_all = conv_choice.lower() == "a"
    if run_all:
        selected_convs = convs
    else:
        try:
            conv_idx = int(conv_choice) - 1
            if not (0 <= conv_idx < len(convs)):
                raise ValueError
        except ValueError:
            error(f"Invalid choice '{conv_choice}'.")
            sys.exit(1)
        selected_convs = [convs[conv_idx]]

    output_dir = _PROJECT_ROOT / "experiments" / prompt_name

    # Summary
    header("Experiment Summary")
    print(f"  Prompt:       {C.CYAN}{prompt_name} (v{prompt_version}){C.RESET}")
    print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
    print(f"  Campaign:     {base_dir}")
    print(f"  Output:       {output_dir}")
    if run_all:
        print(f"  Conversations: {C.CYAN}{len(selected_convs)}{C.RESET}")
    for a_name, a_stem, a_conv in selected_convs:
        cid = get_customer_speaker_id(a_stem, smap)
        indices = compute_customer_utterance_indices(a_conv.utterances, cid)
        print(f"    {C.DIM}{a_stem}: {len(a_conv.utterances)} utterances, {len(indices)} steps{C.RESET}")
    print()

    save_last_config(_SCRIPT_NAME, cfg)
    if not prompt_confirm("Proceed?"):
        info("Aborted.")
        sys.exit(0)

    # Run experiments
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for conv_i, (audio_name, audio_stem, conv) in enumerate(selected_convs):
        if len(selected_convs) > 1:
            header(f"Conversation {conv_i + 1}/{len(selected_convs)}: {audio_stem}")

        labels = speaker_label_map(audio_stem, smap)
        cid = get_customer_speaker_id(audio_stem, smap)
        utterance_indices = compute_customer_utterance_indices(conv.utterances, cid)

        if not utterance_indices:
            warn(f"No customer utterances for '{audio_stem}', skipping")
            continue

        run_name = f"{audio_stem}_v{prompt_version}_{timestamp}"
        info(f"Run: {run_name} ({len(utterance_indices)} steps)")

        # Open output file
        output_dir.mkdir(parents=True, exist_ok=True)
        txt_path = output_dir / f"{run_name}.txt"
        local_file = open(txt_path, "w", encoding="utf-8")
        local_file.write(fmt_local_file_header(
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            model_label=model_label,
            llm_model=llm_model,
            audio_name=audio_name,
            run_name=run_name,
            thinking=thinking_desc,
        ))
        local_file.flush()
        success(f"TXT log: {txt_path}")

        # Main loop
        prev_utterance_index = -1
        step_count = 0
        total_ttft = 0.0
        total_e2e = 0.0

        for step, utterance_index in enumerate(utterance_indices):
            new_start = prev_utterance_index + 1
            new_end = utterance_index

            old_transcript, new_transcript = build_old_new_transcript(
                conv.utterances, new_start, new_end, labels
            )

            if not new_transcript.strip():
                warn(f"Step {step}: empty transcript (idx {new_start}-{new_end}), skipping")
                prev_utterance_index = utterance_index
                continue

            info(f"Step {step}: utterances {new_start}-{new_end}")
            print(f"  {C.DIM}{new_transcript[:120]}{'...' if len(new_transcript) > 120 else ''}{C.RESET}")

            # Build prompt variables
            variables: Dict[str, str] = {
                "old_transcript": old_transcript,
                "new_transcript": new_transcript,
            }
            variables.update(extra_variables)

            # Compile prompt from Langfuse
            try:
                messages, _ = compile_prompt(langfuse_client, prompt_name, variables)
            except Exception as exc:
                error(f"Failed to compile prompt: {exc}")
                prev_utterance_index = utterance_index
                continue

            # Call LLM (no structured output)
            try:
                llm_result = call_llm(
                    messages,
                    provider=llm_provider,
                    model=llm_model,
                    client_kwargs=llm_client_kwargs,
                )
                raw_response = llm_result["content"]
                ttft_ms = llm_result["ttft_ms"]
                e2e_ms = llm_result["e2e_ms"]
                total_ttft += ttft_ms
                total_e2e += e2e_ms

                info(f"LLM responded \u2014 TTFT: {ttft_ms:.0f}ms | E2E: {e2e_ms:.0f}ms")

            except Exception as exc:
                error(f"Step {step} failed: {exc}")
                prev_utterance_index = utterance_index
                continue

            # Console preview
            preview = raw_response.strip()[:200]
            print(f"  {C.DIM}{preview}{'...' if len(raw_response.strip()) > 200 else ''}{C.RESET}\n")

            # Write to TXT log
            ctx_start = max(0, new_start - LOCAL_CONTEXT_WINDOW)
            ctx_end = new_start - 1
            local_file.write(fmt_local_step_block(
                step, ctx_start, ctx_end, new_start, new_end,
                ttft_ms, e2e_ms, conv.utterances, labels, raw_response,
            ))
            local_file.flush()
            step_count += 1
            prev_utterance_index = utterance_index
            progress(step + 1, len(utterance_indices), f"utt={utterance_index}")

            time.sleep(0.5)

        # Footer
        avg_ttft = (total_ttft / step_count) if step_count else 0.0
        avg_e2e = (total_e2e / step_count) if step_count else 0.0
        local_file.write(fmt_footer(
            completed=step_count, failed=len(utterance_indices) - step_count,
            total=len(utterance_indices), avg_ttft=avg_ttft, avg_e2e=avg_e2e,
        ))
        local_file.close()
        success(f"Done: {step_count} steps \u2192 {txt_path}")

    langfuse_client.flush()
    header("Done!")


# ---------------------------------------------------------------------------
# Gate experiment mode
# ---------------------------------------------------------------------------


def build_gate_old_transcript(
    utterances: List[Utterance],
    end_idx: int,
    labels: Dict[int, str],
    gate_decisions: List[str],
    customer_speaker_id: int,
) -> str:
    """Build old_transcript with gate decisions inlined after each customer turn.

    Format:
        Kunden:
          Hallo?
        → NOTHING

        Sælger:
          Jeg ringer fra...

        Kunden:
          Jeg kan ikke skifte.
        → OBJECTION:binding
    """
    if end_idx < 0:
        return ""

    parts: List[str] = []
    current_speaker: Optional[int] = None
    buffer: List[str] = []
    decision_idx = 0  # tracks which gate decision to use

    def flush() -> None:
        nonlocal current_speaker, buffer, decision_idx
        if current_speaker is None or not buffer:
            return
        label = labels.get(current_speaker, f"Speaker {current_speaker}")
        text = f"{label}:\n\n  {' '.join(buffer)}"
        # Append gate decision after customer turns
        if current_speaker == customer_speaker_id and decision_idx < len(gate_decisions):
            text += f"\n→ {gate_decisions[decision_idx]}"
            decision_idx += 1
        parts.append(text)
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
    return "\n\n".join(parts)


def fmt_gate_file_header(
    prompt_name: str,
    prompt_version: int,
    model_label: str,
    llm_model: str,
    audio_name: str,
    state_source: str,
    run_name: str,
    thinking: Optional[str] = None,
) -> str:
    parts = [
        f"{_RULE}\n",
        f"  GATE EXPERIMENT LOG\n",
        f"{_RULE}\n",
        f"  Prompt:       {prompt_name} (v{prompt_version})\n",
        f"  Model:        {model_label} ({llm_model})\n",
    ]
    if thinking:
        parts.append(f"  Thinking:     {thinking}\n")
    parts.extend([
        f"  Conversation: {audio_name}\n",
        f"  State source: {state_source}\n",
        f"  Run:          {run_name}\n",
        f"{_RULE}\n",
    ])
    return "".join(parts)


def build_gate_tools_single() -> List[Dict]:
    """Single intervene tool for gate classification."""
    return [{
        "type": "function",
        "function": {
            "name": "intervene",
            "description": (
                "Signal that this customer turn requires coach intervention. "
                "Only call when you detect a clear objection, momentum issue, or info opportunity. "
                "Do NOT call for greetings, backchannel, normal discovery, or data collection."
            ),
            "parameters": {
                "type": "object",
                "required": ["type", "id"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["objection", "momentum", "info"],
                        "description": "Category of intervention needed.",
                    },
                    "id": {
                        "type": "string",
                        "description": (
                            "Short snake_case label identifying the specific signal. "
                            "E.g. 'timing_binding', 'buy_signal', 'price_data'."
                        ),
                    },
                },
            },
        },
    }]


def build_gate_tools_multi() -> List[Dict]:
    """Multiple coach-style tools for gate classification.

    Reuses the OpenAI-format tool declarations from the coach state patcher,
    but without set_provider_knowledge (not relevant for gate classification).
    """
    sys.path.insert(0, str(_PROJECT_ROOT / "prompts" / "elg_b2c_coach_state_patcher" / "new_prompt"))
    from tool_declarations import build_coach_tools_openai_format_v2
    sys.path.pop(0)
    return build_coach_tools_openai_format_v2(competitor_ids=None)


def parse_gate_decision_from_text(raw: str) -> Tuple[str, Optional[str]]:
    """Parse text-format gate decision. Returns (decision_str, id_or_none).

    'NOTHING' -> ('NOTHING', None)
    'OBJECTION:timing_binding' -> ('OBJECTION:timing_binding', 'timing_binding')
    """
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    for line in text.splitlines():
        line = line.strip()
        if line:
            if ":" in line and not line.startswith("NOTHING"):
                return line, line.split(":", 1)[1]
            return line, None
    return "NOTHING", None


def parse_gate_decision_from_tool_calls(tool_calls: List[Dict]) -> Tuple[str, Optional[str]]:
    """Parse tool-call-format gate decision.

    No tool calls -> ('NOTHING', None)
    intervene(type='objection', id='timing_binding') -> ('OBJECTION:timing_binding', 'timing_binding')
    show_objection_assist(objection_id='timing_binding', ...) -> ('OBJECTION:timing_binding', 'timing_binding')
    show_momentum_assist(...) -> ('MOMENTUM:momentum', 'momentum')
    show_info_card(info_type='provider_comparison', ...) -> ('INFO:provider_comparison', 'provider_comparison')
    """
    if not tool_calls:
        return "NOTHING", None

    tc = tool_calls[0]  # use first tool call
    name = tc["name"]
    args = tc["args"]

    if name == "intervene":
        cat = args.get("type", "unknown").upper()
        tid = args.get("id", "unknown")
        return f"{cat}:{tid}", tid

    if name == "show_objection_assist":
        tid = args.get("objection_id", "unknown")
        return f"OBJECTION:{tid}", tid

    if name == "show_momentum_assist":
        label = args.get("suggestion_label", "momentum").lower().replace(" ", "_")[:30]
        return f"MOMENTUM:{label}", label

    if name == "show_info_card":
        tid = args.get("info_type", "unknown")
        return f"INFO:{tid}", tid

    return f"UNKNOWN:{name}", name


def _collect_gate_inputs() -> Dict[str, Any]:
    """Collect inputs for gate experiment mode."""
    prompt_name = prompt_string("Gate prompt name (from Langfuse)", default="check_move")
    if not prompt_name:
        error("Prompt name is required.")
        sys.exit(1)

    # Gate format selection
    gate_format_idx = prompt_choice("Gate output format", [
        "text — text classification (NOTHING / OBJECTION:binding)",
        "single_tool — one intervene(type, id) function call",
        "multi_tool — multiple coach tools (show_objection_assist, show_momentum_assist, show_info_card)",
    ])
    gate_format = ["text", "single_tool", "multi_tool"][gate_format_idx]

    print(f"\n{C.BOLD}Available models:{C.RESET}")
    for key, entry in AVAILABLE_MODELS.items():
        marker = " (default)" if key == DEFAULT_MODEL_KEY else ""
        print(f"  {C.CYAN}{key}{C.RESET}) {entry['label']}{marker}")
    model_choice = prompt_string("Select model", default=DEFAULT_MODEL_KEY)
    if model_choice not in AVAILABLE_MODELS:
        error(f"Invalid choice '{model_choice}'. Using default.")
        model_choice = DEFAULT_MODEL_KEY

    # History window (sliding window for small model context limits)
    history_turns_str = prompt_string(
        "Max past turns to keep (0 = unlimited)", default="0"
    )
    try:
        history_turns = int(history_turns_str)
    except ValueError:
        history_turns = 0

    # Whether to include current_state in messages sent to the model
    include_state = prompt_confirm("Include state in prompt?", default=True)

    return {
        "experiment_mode": 3,
        "prompt_name": prompt_name,
        "gate_format": gate_format,
        "model_choice": model_choice,
        "history_turns": history_turns,
        "include_state": include_state,
    }


def _write_gate_step(
    f,
    step: int,
    new_start: int,
    new_end: int,
    ttft_ms: float,
    e2e_ms: float,
    call_messages: List[Dict],
    decision: str,
    raw_decision: str,
    reasoning: str,
    tool_calls: List[Dict],
    is_dedup: bool,
) -> None:
    """Write one gate experiment step to the TXT log."""
    f.write(f"\n\n[Step {step} · Utterances {new_start}–{new_end}"
            f" · {ttft_ms:.0f}ms TTFT · {e2e_ms:.0f}ms E2E]\n\n")

    # Full messages sent to the model (skip system prompt)
    f.write("    ╭─ Messages Sent\n")
    for msg in call_messages:
        role = msg.get("role", "?")
        if role == "system":
            continue
        f.write(f"    │\n")
        f.write(f"    │  [{role}]\n")
        content = msg.get("content")
        if content:
            for line in str(content).splitlines():
                f.write(f"    │  {line}\n")
        # Show tool_calls in assistant messages
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                f.write(f"    │  → {fn.get('name', '?')}({fn.get('arguments', '')})\n")
    f.write("    ╰─\n\n")

    # Gate decision
    f.write("    ╭─ Gate Decision\n")
    if tool_calls:
        tc = tool_calls[0]
        args_str = ", ".join(f'{k}="{v}"' for k, v in tc["args"].items())
        f.write(f"    │  {tc['name']}({args_str})\n")
    else:
        f.write(f"    │  {raw_decision}\n")
    if is_dedup:
        f.write(f"    │  → DEDUP (overridden to NOTHING)\n")
    f.write("    ╰─\n")

    # Reasoning
    if reasoning:
        f.write("\n    ╭─ Reasoning\n")
        for line in reasoning.splitlines():
            f.write(f"    │  {line}\n")
        f.write("    ╰─\n")


def run_gate_experiment(cfg: Dict[str, Any]) -> None:
    """Run a gate experiment: evaluate check_move prompt with pre-computed state."""
    header("Gate Experiment")

    prompt_name = cfg["prompt_name"]
    model_choice = cfg["model_choice"]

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

    # Fetch prompt and extract system instruction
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
    success(f"Prompt '{prompt_name}' v{prompt_version}")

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
    model_slug = model_label.lower().replace(" ", "-").replace("(", "").replace(")", "")
    default_run = f"{audio_stem}_v{prompt_version}_{timestamp}"
    run_name = prompt_string("Run name", default=default_run)

    # Summary
    header("Experiment Summary")
    print(f"  Prompt:       {C.CYAN}{prompt_name} (v{prompt_version}){C.RESET}")
    print(f"  Model:        {C.CYAN}{model_label} ({llm_model}){C.RESET}")
    print(f"  Conversation: {C.CYAN}{audio_ref}{C.RESET} ({len(utterances)} utterances, {len(utterance_indices)} steps)")
    print(f"  State source: {C.CYAN}{state_path.name}{C.RESET} ({len(steps)} state steps)")
    print()

    save_last_config(_SCRIPT_NAME, cfg)
    if not prompt_confirm("Proceed?"):
        info("Aborted.")
        sys.exit(0)

    # Open output files
    output_dir = _PROJECT_ROOT / "experiments" / prompt_name
    output_dir.mkdir(parents=True, exist_ok=True)
    txt_path = output_dir / f"{run_name}.txt"
    gate_json_path = output_dir / f"{run_name}.gate.json"

    local_file = open(txt_path, "w", encoding="utf-8")
    local_file.write(fmt_gate_file_header(
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        model_label=model_label,
        llm_model=llm_model,
        audio_name=audio_ref,
        state_source=state_path.name,
        run_name=run_name,
        thinking=thinking_desc,
    ))
    local_file.flush()
    success(f"TXT log: {txt_path}")

    gate_format = cfg.get("gate_format", "text")
    history_turns = cfg.get("history_turns", 0)

    # Build tools based on format
    gate_tools: Optional[List[Dict]] = None
    if gate_format == "single_tool":
        gate_tools = build_gate_tools_single()
    elif gate_format == "multi_tool":
        gate_tools = build_gate_tools_multi()

    # Initialize multi-turn message list
    messages: List[Dict] = [{"role": "system", "content": system_instruction}]

    # Tracking
    gate_decisions: List[str] = []
    raw_decisions: List[str] = []
    reasoning_log: List[str] = []
    tool_calls_log: List[List[Dict]] = []
    seen_ids: Set[str] = set()
    dedup_count = 0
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
            raw_decisions.append("NOTHING")
            reasoning_log.append("")
            tool_calls_log.append([])
            messages.append({"role": "user", "content": f"<new_transcript>\n{new_transcript}\n</new_transcript>"})
            messages.append({"role": "assistant", "content": "NOTHING"})
            prev_utterance_index = utterance_index
            continue

        # Look up accumulated state for this step
        current_state = initial_state
        for s in steps:
            if s["utterance_index"] <= utterance_index:
                current_state = s["accumulated_state"]
            else:
                break

        # Build user message — state only in the latest message
        # Build user message — state only if include_state is enabled
        if cfg.get("include_state", True):
            state_block = f"<current_state>\n{json.dumps(current_state, ensure_ascii=False, indent=2)}\n</current_state>\n\n"
            user_content = f"{state_block}<new_transcript>\n{new_transcript}\n</new_transcript>"
        else:
            user_content = f"<new_transcript>\n{new_transcript}\n</new_transcript>"
        messages.append({"role": "user", "content": user_content})

        info(f"Step {step}: utterances {new_start}-{new_end}")
        print(f"  {C.DIM}{new_transcript[:120]}{'...' if len(new_transcript) > 120 else ''}{C.RESET}")

        # Apply sliding window — keep system msg + last N turn-pairs
        if history_turns > 0:
            non_system = messages[1:]
            user_indices = [i for i, m in enumerate(non_system) if m["role"] == "user"]
            if len(user_indices) > history_turns:
                cut_at = user_indices[-history_turns]
                call_messages = [messages[0]] + non_system[cut_at:]
            else:
                call_messages = messages
        else:
            call_messages = messages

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
            raw_decisions.append(f"ERROR:{exc}")
            reasoning_log.append("")
            tool_calls_log.append([])
            messages.append({"role": "assistant", "content": "NOTHING"})
            prev_utterance_index = utterance_index
            continue

        # Parse decision based on format
        if gate_format == "text":
            decision, decision_id = parse_gate_decision_from_text(llm_result["content"])
        else:
            decision, decision_id = parse_gate_decision_from_tool_calls(llm_result["tool_calls"])

        raw_decision = decision
        reasoning = llm_result["content"].strip()
        step_tool_calls = llm_result["tool_calls"]

        # Code-level dedup
        is_dedup = False
        if decision_id and decision_id in seen_ids:
            is_dedup = True
            dedup_count += 1
            decision = "NOTHING"
        elif decision_id:
            seen_ids.add(decision_id)

        # Track
        gate_decisions.append(decision)
        raw_decisions.append(raw_decision)
        reasoning_log.append(reasoning)
        tool_calls_log.append(step_tool_calls)
        category = decision.split(":")[0] if ":" in decision else decision
        decision_counts[category] = decision_counts.get(category, 0) + 1

        # Append assistant message to history (post-dedup)
        if decision == "NOTHING" or gate_format == "text":
            assistant_content = reasoning if reasoning else decision
            messages.append({"role": "assistant", "content": assistant_content})
        else:
            tc = step_tool_calls[0] if step_tool_calls else None
            if tc and not is_dedup:
                messages.append({
                    "role": "assistant",
                    "content": reasoning or None,
                    "tool_calls": [{
                        "id": f"call_step{step}",
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                    }],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": f"call_step{step}",
                    "content": "ok",
                })
            else:
                messages.append({"role": "assistant", "content": reasoning or "NOTHING"})

        # Console output
        if is_dedup:
            print(f"  {C.YELLOW}{raw_decision} → DEDUP{C.RESET}")
        elif decision != "NOTHING":
            print(f"  {C.GREEN}{decision}{C.RESET}")
        else:
            print(f"  {C.DIM}NOTHING{C.RESET}")
        if reasoning:
            print(f"  {C.DIM}  {reasoning[:100]}{'...' if len(reasoning) > 100 else ''}{C.RESET}")
        print()

        # Write to TXT log
        _write_gate_step(local_file, step, new_start, new_end, ttft_ms, e2e_ms,
                         call_messages, decision, raw_decision, reasoning,
                         step_tool_calls, is_dedup)
        local_file.flush()
        step_count += 1
        prev_utterance_index = utterance_index
        progress(step + 1, len(utterance_indices), f"utt={utterance_index}")

        time.sleep(0.5)

    # Footer
    avg_ttft = (total_ttft / step_count) if step_count else 0.0
    avg_e2e = (total_e2e / step_count) if step_count else 0.0
    local_file.write(fmt_footer(
        completed=step_count, failed=len(utterance_indices) - step_count,
        total=len(utterance_indices), avg_ttft=avg_ttft, avg_e2e=avg_e2e,
    ))
    local_file.write(f"\n  Gate format: {gate_format}\n")
    local_file.write(f"  History window: {'unlimited' if not history_turns else f'{history_turns} turns'}\n")
    local_file.write(f"  Gate decisions: {', '.join(f'{k}={v}' for k, v in sorted(decision_counts.items()))}\n")
    if dedup_count:
        local_file.write(f"  Deduped: {dedup_count}\n")
    local_file.close()

    # Save gate decisions JSON
    gate_output = {
        "conversation": audio_ref,
        "state_source": state_path.name,
        "prompt": f"{prompt_name} (v{prompt_version})",
        "model": model_label,
        "gate_format": gate_format,
        "history_turns": history_turns if history_turns else "unlimited",
        "decisions": gate_decisions,
        "raw_decisions": raw_decisions,
        "reasoning": reasoning_log,
        "dedup_count": dedup_count,
    }
    with gate_json_path.open("w", encoding="utf-8") as f:
        json.dump(gate_output, f, ensure_ascii=False, indent=2)

    success(f"Done: {step_count} steps → {txt_path}")
    success(f"Gate JSON: {gate_json_path}")

    # Print summary
    header("Gate Experiment Complete")
    print(f"  Format:     {C.CYAN}{gate_format}{C.RESET}")
    print(f"  Steps:      {C.CYAN}{step_count}{C.RESET}")
    if decision_counts:
        for cat, count in sorted(decision_counts.items()):
            color = C.GREEN if cat != "NOTHING" else C.DIM
            pct = int(100 * count / step_count) if step_count else 0
            print(f"  {color}{cat}: {count} ({pct}%){C.RESET}")
    if dedup_count:
        print(f"  {C.YELLOW}Deduped: {dedup_count}{C.RESET}")
    if step_count > 0:
        print(f"  Avg TTFT:   {C.CYAN}{avg_ttft:.0f}ms{C.RESET}")
        print(f"  Avg E2E:    {C.CYAN}{avg_e2e:.0f}ms{C.RESET}")

    langfuse_client.flush()
    header("Done!")


def _print_assist_summary(result: Dict[str, Any]) -> None:
    """Print a compact summary for a single assist experiment run."""
    steps = result["steps"]
    shown = result["shown"]
    skipped = result["skipped"]
    failed = result["failed"]
    avg_ttft = result["avg_ttft"]
    avg_e2e = result["avg_e2e"]
    tag_counts = result["tag_counts"]
    local_path = result.get("local_path", "?")

    print(f"  Steps:     {C.CYAN}{steps}{C.RESET}")
    print(f"  Shown:     {C.GREEN}{shown}{C.RESET} ({int(100 * shown / steps) if steps else 0}%)")
    print(f"  Skipped:   {C.DIM}{skipped}{C.RESET} ({int(100 * skipped / steps) if steps else 0}%)")
    print(f"  Failed:    {C.RED}{failed}{C.RESET}")
    completed = shown + skipped
    if completed > 0:
        print(f"  Avg TTFT:  {C.CYAN}{avg_ttft:.0f}ms{C.RESET}")
        print(f"  Avg E2E:   {C.CYAN}{avg_e2e:.0f}ms{C.RESET}")
    if tag_counts:
        tag_str = ", ".join(f"{t}={c}" for t, c in sorted(tag_counts.items()))
        print(f"  Tags:      {C.CYAN}{tag_str}{C.RESET}")
    print(f"  Results:   {C.CYAN}{local_path}{C.RESET}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    header("Langfuse Experiment Runner")

    # --- Config reuse ---
    saved = load_last_config(_SCRIPT_NAME)
    if saved:
        header("Saved Configuration")
        print_saved_summary(saved, _FIELD_LABELS)
        if prompt_confirm("Reuse this configuration?"):
            cfg = saved
        else:
            cfg = None  # will collect fresh below
    else:
        cfg = None

    if cfg is None:
        mode_idx = prompt_choice("Select experiment mode", [
            "Dataset experiment (prompt + model vs Langfuse dataset)",
            "Assist experiment (walk conversation with pre-computed state)",
            "Local transcript experiment (prompt vs local conversations)",
            "Gate experiment (evaluate gate prompt with pre-computed state)",
        ])
        if mode_idx == 0:
            cfg = _collect_dataset_inputs()
        elif mode_idx == 1:
            cfg = _collect_assist_inputs()
        elif mode_idx == 2:
            cfg = _collect_local_inputs()
        else:
            cfg = _collect_gate_inputs()

    mode = cfg["experiment_mode"]
    if mode == 0:
        run_dataset_experiment(cfg)
    elif mode == 1:
        run_assist_experiment(cfg)
    elif mode == 2:
        run_local_experiment(cfg)
    elif mode == 3:
        run_gate_experiment(cfg)


if __name__ == "__main__":
    main()
