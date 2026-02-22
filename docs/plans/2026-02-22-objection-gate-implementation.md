# Objection Gate Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create `objection_gate` prompt files and wire up Baseten streaming + tool calling in the gating experiment runner, targeting <500ms E2E on GPT-OSS 120B.

**Architecture:** Two local prompt files (system prompt + tool schema), a new Baseten provider branch in `call_gate_llm` with streaming + tool call parsing (identical pattern to existing Fireworks/Mistral branches), and a new entry in `AVAILABLE_MODELS`.

**Tech Stack:** Python, OpenAI SDK (for Baseten's OpenAI-compatible API), Langfuse

---

### Task 1: Create prompt files

**Files:**
- Create: `prompts/objection_gate/v1_prompt.txt`
- Create: `prompts/objection_gate/v1_tools.json`

**Step 1: Create the system prompt file**

Create `prompts/objection_gate/v1_prompt.txt`:

```
Reasoning: low

Du lytter til et salgsopkald. Vurdér kundens seneste tur.

## flag_objection
Kunden modstår SÆLGERENS tilbud. Siger nej, afviser pris, afviser at skifte.

hint=true KUN hvis sælgeren har brug for hjælp:
- Sælger virker fastlåst eller gentager sig
- Sælger overser indvendingen eller taler forbi den
- Indvendingen er ny og sælgeren har ikke adresseret den

hint=false hvis sælgeren allerede håndterer det.

IKKE indvending:
- Klager over nuværende udbyder
- Spørgsmål eller opklaring
- Bekræftelser, ja, persondata

## no_action
Alt andet. De fleste ture.
```

**Step 2: Create the tool schema file**

Create `prompts/objection_gate/v1_tools.json`:

```json
[
  {
    "type": "function",
    "function": {
      "name": "flag_objection",
      "description": "Kunden modstår sælgerens tilbud.",
      "parameters": {
        "type": "object",
        "required": ["id", "hint"],
        "additionalProperties": false,
        "properties": {
          "id": {
            "type": "string",
            "description": "snake_case label: binding, pris, timing, ingen_interesse, etc."
          },
          "hint": {
            "type": "boolean",
            "description": "true = sælger har brug for hjælp med denne indvending"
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

**Step 3: Commit**

```bash
git add prompts/objection_gate/v1_prompt.txt prompts/objection_gate/v1_tools.json
git commit -m "feat: add objection_gate v1 prompt and tool schema"
```

---

### Task 2: Add Baseten streaming + tool calling to `call_gate_llm`

**Files:**
- Modify: `scripts/run_experiments.py:577` (insert before the non-streaming fallback at line 578)

**Step 1: Add the Baseten provider branch**

Insert a new `if provider == "baseten":` block before line 578 (`# Non-streaming fallback`). This follows the exact same pattern as the Fireworks branch (lines 444-517) but uses Baseten's API base URL and API key.

```python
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
```

**Step 2: Add Baseten entry to `AVAILABLE_MODELS`**

Add to `AVAILABLE_MODELS` dict (after line 243, before the closing `}`):

```python
    "20": {"provider": "baseten", "model": "openai/gpt-oss-120b", "label": "GPT-OSS 120B (Baseten)"},
```

**Step 3: Verify imports**

`OpenAI` and `load_env_value` are already imported at the top of `run_experiments.py` (used by Fireworks and Mistral branches). No new imports needed.

**Step 4: Commit**

```bash
git add scripts/run_experiments.py
git commit -m "feat: add Baseten streaming + tool calling to call_gate_llm"
```

---

### Task 3: Manual smoke test

**Step 1: Run the gating experiment with the new prompt on Baseten**

```bash
cd scripts
python run_gating_response.py
```

When prompted:
- Gate prompt name: `objection_gate` (or use the check_move prompt first if objection_gate isn't in Langfuse yet — the key test is that Baseten provider works)
- Model: select `20` (GPT-OSS 120B Baseten)
- Input mode: `transcript_window`
- Window: `2`
- Include state: `no`
- Select a state file (conv_5)

**Step 2: Verify results**

Check the output TXT file in `experiments/gating_response/`:
- TTFT should be ~150-250ms
- E2E should be <500ms
- Tool calls should parse correctly (either `flag_objection(id=..., hint=true/false)` or `no_action()`)
- No `NOTHING` entries (which would indicate tool calling failed and fell back to text)

**Step 3: If prompt isn't in Langfuse yet, test with local prompt**

You can temporarily hardcode the system prompt and tools in the experiment runner, or push to Langfuse first. The experiment runner fetches from Langfuse, so the prompt needs to be there for a full test.

---

### Task 4: Push prompt to Langfuse (optional, manual)

This is a manual step using the Langfuse UI or the `/langfuse` skill:
1. Create a new text prompt named `objection_gate` in Langfuse
2. Paste the system prompt from `prompts/objection_gate/v1_prompt.txt`
3. Set the config to include the tool schema under `function_declarations` key (paste from `v1_tools.json`)
4. Label as `latest`
