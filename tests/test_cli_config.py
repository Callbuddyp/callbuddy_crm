"""Tests for scripts/cli_config.py — CLI config persistence."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

# cli_config lives in scripts/, add to path
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from cli_config import save_last_config, load_last_config, print_saved_summary


@pytest.fixture
def config_dir(tmp_path):
    """Patch CONFIG_DIR to use a temp directory."""
    with patch("cli_config.CONFIG_DIR", tmp_path):
        yield tmp_path


class TestSaveLoadConfig:
    def test_save_and_load_roundtrip(self, config_dir):
        cfg = {"prompt_name": "test_prompt", "model_choice": "1"}
        save_last_config("my_script", cfg)
        loaded = load_last_config("my_script")
        assert loaded == cfg

    def test_load_returns_none_when_no_file(self, config_dir):
        assert load_last_config("nonexistent") is None

    def test_save_creates_directory(self, config_dir, tmp_path):
        # Remove the dir so save must create it
        config_dir.rmdir()
        save_last_config("my_script", {"key": "val"})
        assert (config_dir / "my_script.json").exists()

    def test_save_overwrites_previous(self, config_dir):
        save_last_config("s", {"v": 1})
        save_last_config("s", {"v": 2})
        assert load_last_config("s") == {"v": 2}

    def test_load_returns_none_on_corrupt_json(self, config_dir):
        f = config_dir / "bad.json"
        f.write_text("not json{{{")
        assert load_last_config("bad") is None


class TestPrintSavedSummary:
    def test_prints_all_fields(self, capsys):
        cfg = {"prompt_name": "foo", "model": "bar"}
        labels = {"prompt_name": "Prompt", "model": "Model"}
        print_saved_summary(cfg, labels)
        out = capsys.readouterr().out
        assert "Prompt" in out
        assert "foo" in out
        assert "Model" in out
        assert "bar" in out

    def test_skips_fields_without_labels(self, capsys):
        cfg = {"a": "1", "b": "2"}
        labels = {"a": "Alpha"}
        print_saved_summary(cfg, labels)
        out = capsys.readouterr().out
        assert "Alpha" in out
        assert "1" in out
        # "b" has no label, should not appear
        assert "2" not in out
