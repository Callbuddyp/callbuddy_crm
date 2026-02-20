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
