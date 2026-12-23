"""Data-side contracts: PipelineContext and ModelInputBatch (spec_data_zh.md §1.1).

``PipelineContext`` is the MODEL-boundary product only. The preprocessor chain
does NOT pass it around: processors run on a plain ``dict`` (their private
transport — index keys, raw decoded slots, intermediates), and the dataset
layer assembles this dataclass once, after the chain.

Normative points:

- Exactly ONE context class serves both data tracks (LeRobot robot domain and
  the Lance driving store). Domain differences are expressed by *who fills a
  slot and how*, never by extra types.
- ``ModelInputBatch`` is frozen and pure-tensor; only these fields cross into
  ``BaseArchitecture.forward()``. VAE latents, text embeddings, VACE
  conditioning and other model-side GPU artifacts are deliberately absent.
- Multi-camera resolution tiers (front > side > rear) survive THROUGH the
  visual encoder: per-cam encode -> flatten-to-tokens -> concat in config
  camera order, merged MODEL-SIDE — never in the preprocessor chain.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from torch import Tensor


@dataclass
class PipelineContext:
    """Model-boundary contract: exactly what one training slice hands to the
    collate/model path. Produced by ``_assemble_context`` at the END of the
    preprocessor chain; the chain itself runs on a plain dict (free-form
    inter-processor transport — index keys, raw decoded slots, intermediates
    live only there and never appear here). Exactly one context class serves
    both data tracks; domain differences are expressed by *who fills a slot
    and how*, never by extra types."""

    # ── Identity (collate / mixture logging / eval auditing) ─────────────────
    # Join key for logs / eval / resume auditing.
    sample_id: str
    # Which dataset/table this slice came from (mixture logging, per-source metrics).
    source_name: str
    # From weighters (constant / success_rate / progress_delta); 1.0 = plain BC.
    sample_weight: float = 1.0

    # ── Processed visuals (exactly one layout per chain) ─────────────────────
    # wam_canvas or qwen_vl_patch layout (see ModelInputBatch).
    pixel_values: Optional[Tensor] = None
    # standard_tensor mode, {cam: [T_obs, C, H_cam, W_cam]} at tier resolution.
    pixel_values_by_cam: Optional[Dict[str, Tensor]] = None
    # qwen_vl_patch only, [N_img, 3].
    image_grid_thw: Optional[Tensor] = None
    # [T_obs] bool — observation-window frame validity (WAM loss masking).
    video_mask: Optional[Tensor] = None

    # ── Language (exactly one path: raw WAM string XOR tokenized VLA ids) ────
    # WAM path: raw string; model-side text encode.
    prompt: Optional[str] = None
    # VLA path (tokenized in the worker).
    input_ids: Optional[Tensor] = None
    attention_mask: Optional[Tensor] = None
    # -100 on prompt tokens when cot_text present.
    vlm_labels: Optional[Tensor] = None

    # ── Processed state / action ──────────────────────────────────────────────
    # [T_hist, D_enc] (T_hist=1 for robot proprio).
    ego_state_tensor: Optional[Tensor] = None
    # Per-dim validity of ego_state_tensor ([D] or [T_hist, D]). Track A readers
    # emit it today ("proprio_mask"); driving state is always fully valid ⇒ None.
    ego_state_mask: Optional[Tensor] = None
    # [T_pred, D_action].
    gt_trajectory_norm: Optional[Tensor] = None
    # [T_pred] or [T_pred, D_action] bool.
    trajectory_mask: Optional[Tensor] = None

    # ── e2e-aligned control supervision (P3; PHYSICAL units, never normalized) ──
    # The model predicts (a_lon, dyaw); loss weights — not statistics — balance
    # their magnitudes, so these stay raw. xy / yaw keep flowing through the
    # normalized ``gt_trajectory_norm`` block above.
    # [T_pred, 1] longitudinal acceleration (m/s^2).
    gt_future_alon: Optional[Tensor] = None
    # [T_pred, 1] raw yaw rate (rad/s).
    gt_future_dyaw: Optional[Tensor] = None
    # [T_pred, 2] physical ego-frame (x, y) in meters.
    gt_future_trajectory: Optional[Tensor] = None
    # [T_pred, 2] physical ego-frame velocity (vx, vy) in m/s.
    gt_future_vxvy: Optional[Tensor] = None
    # [6] rollout initial condition (x, y, yaw, v, a, dyaw) at the anchor frame.
    ego_current_state: Optional[Tensor] = None

    # ── Optional 3D obstacle supervision (Track B) ──────────────────────────
    obstacles_3d: Optional[Tensor] = None
    obstacles_mask: Optional[Tensor] = None


@dataclass(frozen=True)
class ModelInputBatch:
    """Pure-tensor batch. Only these cross into ``BaseArchitecture.forward()``.

    Resolution heterogeneity survives THROUGH the visual encoder: each camera is
    encoded at its own tier; the streams merge only after per-cam flatten-to-
    tokens, model-side. Three layouts, exactly one per batch:

      wam_canvas       pixel_values [B, T_obs, C, H_canvas, W_canvas]
      standard_tensor  pixel_values_by_cam {cam: [B, T_obs, C, H_cam, W_cam]}
      qwen_vl_patch    pixel_values packed per-image patches + image_grid_thw
    """

    # Visuals (exactly one of the three layouts per preprocessor chain).
    pixel_values: Optional[Tensor] = None
    pixel_values_by_cam: Optional[Dict[str, Tensor]] = None
    image_grid_thw: Optional[Tensor] = None

    # [B, T_obs] bool, frame validity (WAM).
    video_mask: Optional[Tensor] = None

    # Language (exactly one path: raw WAM strings XOR tokenized VLA ids).
    prompt: Optional[List[str]] = None
    input_ids: Optional[Tensor] = None
    attention_mask: Optional[Tensor] = None
    vlm_labels: Optional[Tensor] = None

    # State / action supervision.
    ego_state_tensor: Optional[Tensor] = None
    # Per-dim state validity, [B, T_hist, D] (or [B, D]).
    ego_state_mask: Optional[Tensor] = None
    gt_trajectory_norm: Optional[Tensor] = None
    # [B, T_pred] bool, or [B, T_pred, D_action] for per-dim validity (robot
    # 80-D reserved dims). Subsumes action_is_pad.
    trajectory_mask: Optional[Tensor] = None

    # e2e-aligned control supervision, physical units (see PipelineContext).
    # [B, T_pred, 1] longitudinal acceleration / raw yaw rate.
    gt_future_alon: Optional[Tensor] = None
    gt_future_dyaw: Optional[Tensor] = None
    # [B, T_pred, 2] physical ego-frame (x, y) / (vx, vy).
    gt_future_trajectory: Optional[Tensor] = None
    gt_future_vxvy: Optional[Tensor] = None
    # [B, 6] rollout initial condition (x, y, yaw, v, a, dyaw).
    ego_current_state: Optional[Tensor] = None

    # Optional 3D obstacle supervision: [B, N_obs, 10] and [B, N_obs] bool.
    obstacles_3d: Optional[Tensor] = None
    obstacles_mask: Optional[Tensor] = None

    # [B] float32.
    sample_weights: Optional[Tensor] = None