"""Shared CLI config persistence — save/load last-used inputs per script."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

CONFIG_DIR = Path(__file__).resolve().parent / ".cli_configs"

# ANSI helpers (minimal, matches existing script style)
_CYAN = "\033[36m"
_RESET = "\033[0m"


def save_last_config(script_name: str, config: Dict[str, Any]) -> None:
    """Save config dict to scripts/.cli_configs/<script_name>.json."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_DIR / f"{script_name}.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")


def load_last_config(script_name: str) -> Optional[Dict[str, Any]]:
    """Load saved config, or None if not found / corrupt."""
    path = CONFIG_DIR / f"{script_name}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def print_saved_summary(config: Dict[str, Any], field_labels: Dict[str, str]) -> None:
    """Print a formatted summary of saved config values."""
    for key, label in field_labels.items():
        if key in config:
            val = config[key]
            print(f"  {label + ':':<20s} {_CYAN}{val}{_RESET}")
