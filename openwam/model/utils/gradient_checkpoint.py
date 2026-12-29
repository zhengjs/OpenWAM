"""Unified enum-dispatched gradient checkpointing helper for VLM and DiT blocks."""

from __future__ import annotations

from typing import Any, Callable

import torch

from openwam.utils.enums import GradientCheckpointingMode


def _direct_forward(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    return fn(*args, **kwargs)


def _recompute_forward(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("use_reentrant", False)
    return torch.utils.checkpoint.checkpoint(fn, *args, **kwargs)


def _offload_forward(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("use_reentrant", False)
    with torch.autograd.graph.save_on_cpu():
        return torch.utils.checkpoint.checkpoint(fn, *args, **kwargs)


_FORWARD_BY_MODE: dict[GradientCheckpointingMode, Callable[..., Any]] = {
    GradientCheckpointingMode.NONE: _direct_forward,
    GradientCheckpointingMode.RECOMPUTE: _recompute_forward,
    GradientCheckpointingMode.OFFLOAD: _offload_forward,
}


def gradient_checkpoint_forward(
    fn: Callable[..., Any],
    mode: GradientCheckpointingMode,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute ``fn(*args, **kwargs)`` under the dispatch table for ``mode``."""
    return _FORWARD_BY_MODE[mode](fn, *args, **kwargs)


__all__ = ["_FORWARD_BY_MODE", "gradient_checkpoint_forward"]
