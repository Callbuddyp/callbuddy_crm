# Parallel "All state files" mode — run_experiments.py

**Date:** 2026-02-20

## Problem

The "All state files" branch in `run_assist_experiment()` (`scripts/run_experiments.py`) processes each `.state.json` file sequentially. Each file is fully independent, so wall-clock time scales linearly with the number of files. Runs are I/O-bound (LLM API latency), so parallelism yields near-linear speedup.

## Solution

Add a `max_workers` prompt before the run starts. Use `concurrent.futures.ThreadPoolExecutor` to run `run_single_assist()` calls concurrently up to that limit.

## Scope

Only the `else` branch of `run_assist_experiment()` (lines ~1552–1617) changes. No other functions are touched.

## Design

### New prompt

After confirming "Proceed?", prompt:

```
Parallel workers [1-5, default=5]:
```

Where the default is `min(len(state_files), 5)` (capped at 5 to avoid hammering rate limits). Entering 1 gives identical sequential behavior.

### Execution

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def _run_one(state_path, ...):
    state_data = load_state_file(state_path)
    audio_stem = ...
    run_name = f"{model_slug}_{prompt_name}_v{prompt_version}_{audio_stem}_{timestamp}"
    result = run_single_assist(langfuse_client=langfuse_client, ..., state_path=state_path, run_name=run_name)
    result["state_file"] = state_path.name
    return result

with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = {executor.submit(_run_one, sf): sf for sf in state_files}
    for future in as_completed(futures):
        result = future.result()
        all_results.append(result)
```

### Thread safety

`run_single_assist()` is already self-contained:
- Writes to its own uniquely-named `.txt` file
- Has its own local counters (shown, skipped, failed, etc.)
- The Langfuse client is used read-only for prompt fetching and write-only via `item.run()` context managers — the SDK is thread-safe

### Console output

Step-level `info()`/`success()` prints from multiple workers will interleave. This is acceptable for a dev tool — per-file `.txt` results remain clean and are the authoritative output.

### `time.sleep(0.5)` inside `run_single_assist`

Stays unchanged. It rate-limits per-step within each conversation, which remains correct per-worker.

### Aggregate summary

Unchanged — collected after all futures resolve, same format as today.

## Files changed

- `scripts/run_experiments.py` — only the `else` branch in `run_assist_experiment()`, plus `from concurrent.futures import ThreadPoolExecutor, as_completed` import
