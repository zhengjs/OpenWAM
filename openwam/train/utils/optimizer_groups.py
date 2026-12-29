"""Optimizer group helpers for scale-oriented OpenWAM training."""

from __future__ import annotations

import torch


def build_trainable_parameters(model, *, action_lr=None, video_lr=None):
    """Bucket every trainable top-level param by owner, then build optimizer groups:

    - ``video_backbone`` → optional ``video_lr``
    - ``action_backbone`` → optional ``action_lr``
    - every other trainable top-level module or direct architecture parameter
      (tri_system's ``vlm_backbone`` / ``understanding_expert``, VLA's
      ``trajectory_embed`` / ``connector``, …) → the optimizer base
      ``learning_rate``, never a per-group override.

    Source of truth: ``BaseArchitecture.get_trainable_modules()`` (top-level
    children and direct ``nn.Parameter``s that hold ``requires_grad=True``).
    Only ``requires_grad`` params are collected, so the model yaml ``freeze:``
    list — which flips ``requires_grad`` — is the single gate for trainability;
    frozen params never reach the optimizer. With no per-group LR override,
    returns a flat param list; otherwise returns groups.
    """
    action_params, video_params, other_params = [], [], []
    for name, item in model.architecture.get_trainable_modules().items():
        if name == "video_backbone":
            bucket = video_params
        elif name == "action_backbone":
            bucket = action_params
        else:
            bucket = other_params

        if isinstance(item, torch.nn.Parameter):
            if item.requires_grad:
                bucket.append(item)
        else:
            bucket.extend(param for param in item.parameters() if param.requires_grad)

    if action_lr is None and video_lr is None:
        return action_params + video_params + other_params

    # action / video may carry their own LR; "other" always rides the base LR (lr=None).
    groups = []
    for params, lr in [(action_params, action_lr), (video_params, video_lr), (other_params, None)]:
        if not params:
            continue
        group = {"params": params}
        if lr is not None:
            group["lr"] = lr
        groups.append(group)
    return groups


__all__ = ["build_trainable_parameters"]
