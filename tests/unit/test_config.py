"""Unit tests for typed configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_platform.config.settings import EnvSettings, TrainingConfig, load_training_config


def test_load_default_yaml_config() -> None:
    cfg = load_training_config(Path("configs/training/default.yaml"))
    assert cfg.seed == 42
    assert cfg.features.target_column == "Churn"
    assert cfg.split.cv_folds == 5
    assert cfg.split.test_size == 0.2


def test_missing_config_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_training_config(Path("configs/does_not_exist.yaml"))


def test_invalid_yaml_root_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_training_config(bad_yaml)


def test_env_settings_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MLFORGE_SEED", "99")
    monkeypatch.setenv("MLFORGE_OUTPUT_DIR", str(tmp_path / "out"))
    env = EnvSettings(_env_file=None)
    cfg = load_training_config(config_path=None, env_settings=env)
    assert cfg.seed == 99
    assert cfg.output_dir == tmp_path / "out"
    assert isinstance(cfg, TrainingConfig)
