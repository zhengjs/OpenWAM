"""Tests for openwam/train/config_freezer.py (spec_zh.md §4.2)."""

import json
import subprocess

from omegaconf import OmegaConf
import pytest

from openwam.train.config_freezer import collect_git_meta, freeze_config, load_frozen_config


def test_freeze_config_resolves_interpolations_and_writes_git_meta(tmp_path):
    cfg = OmegaConf.create({
        "dataloader": {"dataset_dir": "/data/drv", "stats_path": "${dataloader.dataset_dir}/stats.json"},
        "project": {"name": "smoke"},
    })
    out_dir = tmp_path / "run_0"
    freeze_config(out_dir, cfg)

    raw_text = (out_dir / "config.yaml").read_text(encoding="utf-8")
    assert "${dataloader.dataset_dir}" not in raw_text
    loaded = load_frozen_config(out_dir)
    assert loaded.dataloader.stats_path == "/data/drv/stats.json"

    meta = json.loads((out_dir / "git_meta.json").read_text(encoding="utf-8"))
    assert set(meta) == {"commit", "dirty", "diff"}
    assert isinstance(meta["commit"], str) and len(meta["commit"]) >= 7


def test_freeze_config_is_write_once(tmp_path):
    out_dir = tmp_path / "run_1"
    freeze_config(out_dir, OmegaConf.create({"x": 1}))
    freeze_config(out_dir, OmegaConf.create({"x": 2}))
    assert load_frozen_config(out_dir).x == 1


def test_load_frozen_config_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.yaml not found"):
        load_frozen_config(tmp_path)


def test_collect_git_meta_tracks_dirty_diff(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=tmp_path, check=True)
    f = tmp_path / "a.txt"
    f.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    clean = collect_git_meta(repo_root=tmp_path)
    assert clean["dirty"] is False
    assert clean["diff"] == ""

    f.write_text("v2\n", encoding="utf-8")
    dirty = collect_git_meta(repo_root=tmp_path)
    assert dirty["dirty"] is True
    assert "-v1" in dirty["diff"] and "+v2" in dirty["diff"]
