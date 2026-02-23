# Binary Objection Classifier Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a text-based binary objection classifier gate format to the existing gating experiment runner, using a separate `call_gate_llm_text` function instead of tool-calling.

**Architecture:** New `gate_format` CLI option (`tool_calling` vs `text_binary`). When `text_binary`, a dedicated `call_gate_llm_text` streams text without tool schemas, and `parse_binary_response` extracts reasoning + YES/NO + objection ID from the `REASONING\n###\nYES id` format. The rest of the experiment infrastructure (windowing, state, logging, dedup) is reused unchanged.

**Tech Stack:** Python, OpenAI SDK (streaming), Groq SDK, regex parsing

**Design doc:** `docs/plans/2026-02-23-binary-objection-classifier-design.md`

---

### Task 1: Add `call_gate_llm_text` to `run_experiments.py`

**Files:**
- Modify: `scripts/run_experiments.py` (after `call_gate_llm`, ~line 644)

**Step 1: Add the function**

Add `call_gate_llm_text` right after `call_gate_llm` (after line 643). This is a text-only streaming function — same provider support but no tool schema, no tool_calls accumulation:

```python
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
```

**Step 2: Add to exports**

The function is imported by `run_gating_response.py` via `from run_experiments import ...`. Add `call_gate_llm_text` to the import on line 41 of `scripts/run_gating_response.py`.

**Step 3: Verify syntax**

Run: `python -c "import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_experiments"`
Expected: No errors

**Step 4: Commit**

```
feat: add call_gate_llm_text for text-only streaming gate calls
```

---

### Task 2: Add `parse_binary_response` and `format_binary_decision` to `run_gating_response.py`

**Files:**
- Modify: `scripts/run_gating_response.py` (after `format_decision`, ~line 348)

**Step 1: Add `import re` at top of file**

Add `import re` to the imports section (around line 18).

**Step 2: Add the parser and decision formatter**

After `format_decision` (line 348), add:

```python
def parse_binary_response(raw: str) -> Dict[str, Any]:
    """Parse text-binary gate output: REASONING\\n###\\nYES objection_id | NO.

    Returns {"answer": "YES"|"NO"|None, "reasoning": str, "id": str|None}
    """
    parts = raw.split("###")

    if len(parts) < 2:
        # Fallback: look for ANSWER/YES/NO anywhere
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
        return "NOTHING", None
```

**Step 3: Verify syntax**

Run: `python -c "import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_gating_response"`
Expected: No errors

**Step 4: Commit**

```
feat: add parse_binary_response and format_binary_decision
```

---

### Task 3: Add `gate_format` CLI option and wire up `text_binary` path

**Files:**
- Modify: `scripts/run_gating_response.py`
  - `_FIELD_LABELS` dict (~line 58)
  - `collect_inputs` (~line 278)
  - `run_gating_experiment` (~line 410)

**Step 1: Add `gate_format` to `_FIELD_LABELS`**

At line 65, add `"gate_format": "Gate format",` to the dict.

**Step 2: Add gate format selection to `collect_inputs`**

After model selection (line 292), before input mode selection (line 294), add:

```python
    # Gate format selection
    gate_format_idx = prompt_choice("Select gate format", [
        "tool_calling — function calling (current behavior)",
        "text_binary — text output: REASONING ### YES/NO + objection ID",
    ])
    gate_format = ["tool_calling", "text_binary"][gate_format_idx]
```

Add `"gate_format": gate_format,` to the `cfg` dict (around line 315).

**Step 3: Branch in `run_gating_experiment` for tool loading**

In `run_gating_experiment`, after prompt fetching (~line 475), replace the tool extraction block (lines 477-484) with:

```python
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
```

**Step 4: Branch in the LLM call + decision parsing inside `_run_single_conversation`**

Replace the LLM call block (lines 657-684) with a branch:

```python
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
                decision, dedup_id = format_binary_decision(parsed)
                reasoning = parsed["reasoning"]
                step_tool_calls = []
            else:
                step_tool_calls = llm_result["tool_calls"]
                reasoning = llm_result["content"].strip()
                decision = format_decision(step_tool_calls)
```

The rest of the loop (gate_decisions.append, multi-turn history, decision_counts, write_step) works unchanged because `step_tool_calls` is `[]` for text_binary, and `decision`/`reasoning` are strings in both paths.

**Step 5: Update decision_counts for text_binary**

The existing decision_counts block (lines 691-695) keys on function name. For text_binary, key on the decision string instead. Replace:

```python
            if step_tool_calls:
                fn_name = step_tool_calls[0]["name"]
                decision_counts[fn_name] = decision_counts.get(fn_name, 0) + 1
            else:
                decision_counts["NOTHING"] = decision_counts.get("NOTHING", 0) + 1
```

with:

```python
            if gate_format == "text_binary":
                decision_counts[decision] = decision_counts.get(decision, 0) + 1
            elif step_tool_calls:
                fn_name = step_tool_calls[0]["name"]
                decision_counts[fn_name] = decision_counts.get(fn_name, 0) + 1
            else:
                decision_counts["NOTHING"] = decision_counts.get("NOTHING", 0) + 1
```

**Step 6: Update summary display**

In the summary section (~line 513), add gate_format display. After the `Tools` line:

```python
    if gate_format == "text_binary":
        print(f"  Gate format:  {C.CYAN}text_binary{C.RESET}")
    print(f"  Tools:        {C.CYAN}{', '.join(tool_names)}{C.RESET}")
```

**Step 7: Add `call_gate_llm_text` to the import**

On line 41 of `run_gating_response.py`, add `call_gate_llm_text` to the import from `run_experiments`.

**Step 8: Verify syntax**

Run: `python -c "import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_gating_response"`
Expected: No errors

**Step 9: Commit**

```
feat: add text_binary gate format option to gating experiment runner
```
