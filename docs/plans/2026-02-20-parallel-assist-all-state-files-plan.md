# Parallel Assist All-State-Files Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a `max_workers` prompt to the "All state files" branch of `run_assist_experiment()` so multiple state files are processed concurrently using `ThreadPoolExecutor`.

**Architecture:** The "All state files" loop in `run_assist_experiment()` is replaced with a `ThreadPoolExecutor` that submits one `run_single_assist()` future per state file. A `max_workers` prompt (default = min(N, 5)) lets the user control concurrency. Results are collected via `as_completed()`. No other functions change.

**Tech Stack:** Python stdlib `concurrent.futures` (ThreadPoolExecutor, as_completed). No new dependencies.

---

### Task 1: Add import and unit test for the workers prompt helper

**Files:**
- Modify: `scripts/run_experiments.py` — top of file, imports section
- Create: `tests/test_parallel_assist.py`

**Step 1: Write the failing test**

```python
# tests/test_parallel_assist.py
import sys
from pathlib import Path

# Make scripts/ importable
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))

from run_experiments import _parse_max_workers


def test_parse_max_workers_valid():
    assert _parse_max_workers("3", 5) == 3


def test_parse_max_workers_default():
    assert _parse_max_workers("", 5) == 5


def test_parse_max_workers_clamps_to_total():
    assert _parse_max_workers("10", 3) == 3


def test_parse_max_workers_invalid_falls_back_to_default():
    assert _parse_max_workers("abc", 4) == 4


def test_parse_max_workers_zero_falls_back_to_default():
    assert _parse_max_workers("0", 4) == 4
```

**Step 2: Run test to verify it fails**

```bash
cd /Users/mikkeldahl/callbuddy_service
python -m pytest tests/test_parallel_assist.py -v
```

Expected: `ImportError` or `AttributeError: module 'run_experiments' has no attribute '_parse_max_workers'`

**Step 3: Add the import and helper to `run_experiments.py`**

Add to the stdlib imports block near the top (around line 11, after `import time`):

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
```

Add this helper function just before `run_assist_experiment()` (around line 1445):

```python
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
```

**Step 4: Run test to verify it passes**

```bash
cd /Users/mikkeldahl/callbuddy_service
python -m pytest tests/test_parallel_assist.py -v
```

Expected: 5 tests PASS

**Step 5: Commit**

```bash
git add scripts/run_experiments.py tests/test_parallel_assist.py
git commit -m "feat(experiments): add _parse_max_workers helper and ThreadPoolExecutor import"
```

---

### Task 2: Replace sequential loop with parallel execution

**Files:**
- Modify: `scripts/run_experiments.py:1552-1617` — the `else` branch in `run_assist_experiment()`

**Step 1: Locate the exact block to replace**

The `else` branch starts after `if mode_idx == 0:` (single state file). It looks like:

```python
    else:
        # --- All state files ---
        state_options = [str(f.relative_to(_PROJECT_ROOT)) for f in state_files]
        info(f"Found {len(state_files)} state file(s):")
        for opt in state_options:
            print(f"    {C.DIM}{opt}{C.RESET}")

        # Summary + confirm
        header("Experiment Summary")
        ...

        if not prompt_confirm("Proceed?"):
            info("Aborted.")
            sys.exit(0)

        all_results: List[Dict[str, Any]] = []
        for sf_idx, state_path in enumerate(state_files):
            state_data = load_state_file(state_path)
            audio_ref = state_data.get("conversation", "unknown")
            audio_stem = audio_ref.rsplit(".", 1)[0] if "." in audio_ref else audio_ref

            run_name = f"{model_slug}_{prompt_name}_v{prompt_version}_{audio_stem}_{timestamp}"

            header(f"Conversation {sf_idx + 1}/{len(state_files)}: {state_path.name}")
            result = run_single_assist(
                langfuse_client=langfuse_client,
                ...
                state_path=state_path,
                run_name=run_name,
            )
            result["state_file"] = state_path.name
            all_results.append(result)
            _print_assist_summary(result)

        # Aggregate summary ...
```

**Step 2: Replace the run loop portion**

Keep everything before `all_results: List[...]` unchanged (the listing, summary, confirm prompt). Replace from `all_results: List[...]` onwards (up to but not including the aggregate summary block) with:

```python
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
```

Note: remove the old `for sf_idx, state_path in enumerate(state_files):` loop and its body entirely.

**Step 3: Manual smoke test**

```bash
cd /Users/mikkeldahl/callbuddy_service/scripts
python run_experiments.py
# Select: Assist experiment
# Select: All state files
# Enter workers: 1
# Verify: runs sequentially as before, summary prints correctly
```

```bash
# Run again with workers > 1 (e.g. 2) if you have ≥2 state files
# Verify: both conversations progress simultaneously, results collected, aggregate summary correct
```

**Step 4: Run unit tests to confirm nothing regressed**

```bash
cd /Users/mikkeldahl/callbuddy_service
python -m pytest tests/test_parallel_assist.py -v
```

Expected: 5 tests PASS

**Step 5: Commit**

```bash
git add scripts/run_experiments.py
git commit -m "feat(experiments): parallelize all-state-files assist mode with ThreadPoolExecutor"
```
