"""Config freezing and git provenance capture (spec_zh.md §4.2).

Writes the fully-resolved Hydra config (``config.yaml``, write-once) and git
provenance (``git_meta.json``: ``{commit, dirty, diff}``) into a training/run
output directory, and provides ``load_frozen_config(ckpt_dir)`` as the single
config-loading entry point for evaluation and deployment.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

__all__ = ["collect_git_meta", "freeze_config", "load_frozen_config"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_git(args: list[str], cwd: Path) -> Optional[str]:
    """Run a git command safely; return stripped stdout or None on failure."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def collect_git_meta(repo_root: Optional[Path] = None) -> dict[str, Any]:
    """Capture ``{commit, dirty, diff}`` for the active repository."""
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    commit_out = _run_git(["rev-parse", "HEAD"], root)
    if commit_out is None:
        return {"commit": None, "dirty": None, "diff": ""}

    commit = commit_out.strip()
    status_out = _run_git(["status", "--porcelain"], root)
    dirty = bool(status_out.strip()) if status_out is not None else None
    diff_out = _run_git(["diff", "HEAD"], root)
    if diff_out is None:
        diff_out = _run_git(["diff"], root) or ""
    return {
        "commit": commit,
        "dirty": dirty,
        "diff": diff_out,
    }


def freeze_config(
    output_dir: str | os.PathLike,
    cfg: Any,
    *,
    repo_root: Optional[Path] = None,
) -> Path:
    """Resolve all Hydra interpolations and write ``config.yaml`` + ``git_meta.json``.

    Write-once per directory: if ``config.yaml`` already exists (e.g. reused
    resume directory), neither file is overwritten.
    """
    out = Path(output_dir)
    config_path = out / "config.yaml"
    git_meta_path = out / "git_meta.json"
    out.mkdir(parents=True, exist_ok=True)

    if not config_path.exists():
        oc_cfg = cfg if OmegaConf.is_config(cfg) else OmegaConf.create(cfg)
        resolved_yaml = OmegaConf.to_yaml(oc_cfg, resolve=True)
        config_path.write_text(resolved_yaml, encoding="utf-8")
        logger.info("Saved resolved config to %s", config_path)

    if not git_meta_path.exists():
        git_meta = collect_git_meta(repo_root=repo_root)
        git_meta_path.write_text(json.dumps(git_meta, indent=2), encoding="utf-8")
        logger.info("Saved git metadata to %s", git_meta_path)

    return config_path


def load_frozen_config(ckpt_dir: str | os.PathLike) -> DictConfig:
    """Load the frozen ``config.yaml`` from a checkpoint directory."""
    config_path = Path(ckpt_dir) / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.yaml not found in {ckpt_dir}")
    return OmegaConf.load(str(config_path))
