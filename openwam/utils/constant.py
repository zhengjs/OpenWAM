"""Chain dict key vocabulary (spec_data_zh.md §5).

The preprocessor chain runs on a plain dict (see ``base.py``): the dataset
layer seeds it, processors consume/produce keys. This class is the SINGLE
definition of every key name — processors declare
``REQUIRED_KEYS``/``PRODUCED_KEYS`` with these constants, dict access goes
through them, so a rename edits one line here.

Pure data class: no methods, no state. Values are plain strings usable
directly as dict keys.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

#: Canonical driving surround-camera order shared across data preprocessing,
#: prompt construction, collation, and multi-view vision packing.
CAM_ORDER: tuple[str, ...] = (
    "cam_front",
    "cam_front_tele",
    "cam_front_left",
    "cam_front_right",
    "cam_rear_left",
    "cam_rear_right",
    "cam_rear",
)


def order_camera_keys(keys: Iterable[str], camera_order: Optional[Sequence[str]] = None) -> List[str]:
    """Return ``keys`` ordered deterministically by ``camera_order`` (default ``CAM_ORDER``).

    When ``camera_order`` is explicitly given, enforces an exact set match
    against ``keys``. When falling back to ``CAM_ORDER``, canonical cameras
    appear first in ``CAM_ORDER`` order and any extra/custom camera names follow
    in sorted order (independent of dict insertion order).
    """
    key_list = list(keys)
    key_set = set(key_list)
    if camera_order is not None:
        missing = set(camera_order) - key_set
        extra = key_set - set(camera_order)
        if missing or extra:
            raise ValueError(f"camera_order mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
        return list(camera_order)
    rank = {cam: i for i, cam in enumerate(CAM_ORDER)}
    return sorted(key_list, key=lambda cam: (0, rank[cam]) if cam in rank else (1, cam))


def build_camera_boundary_tokens(cam_names: Sequence[str]) -> tuple[str, ...]:
    """Build ``<cam_{stem}_start>`` / ``<cam_{stem}_end>`` boundary tokens for ``cam_names``."""
    tokens: List[str] = []
    for cam in cam_names:
        stem = cam[4:] if cam.startswith("cam_") else cam
        tokens.extend((f"<cam_{stem}_start>", f"<cam_{stem}_end>"))
    return tuple(tokens)


#: Placeholder token filling ``input_ids`` for appended learnable query slots
#: (see ``QwenMultimodalView.query_token_id``). Query slots are VALID tokens
#: (attention_mask=1) whose embeddings bypass ``input_ids`` via ``inputs_embeds``.
QUERY_TOKEN: str = "<|query|>"

#: Unified special tokens registered into the VLM tokenizer & embedding table at init.
#: Add or remove architecture-level boundary/control tokens here.
VLM_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|traj_start|>",
    "<|traj_end|>",
    QUERY_TOKEN,
    # *build_camera_boundary_tokens(CAM_ORDER),
)


class DatasetKey:
    """Every dict key that crosses a preprocessor-chain boundary."""

    # ── Dataset-seeded: index metadata (Lance row / adapter) ─────────────────
    SAMPLE_ID = "sample_id"                # join key for logs / eval auditing
    CLIP_URI = "clip_uri"                  # storage locator (decoder-only)
    ANCHOR_TIMESTAMP_US = "anchor_timestamp_us"  # sync origin
    CAM_FRAME_OFFSETS = "cam_frame_offsets"      # per-cam read plan {cam: [idx]}
    SOURCE_NAME = "source_name"            # dataset/table identity
    NAV_INSTRUCTION = "nav_instruction"    # task instruction ("" = no language)
    COT_TEXT = "cot_text"                  # chain-of-thought target
    SCENE_TAGS = "scene_tags"              # filtering / stratification
    SAMPLE_WEIGHT = "sample_weight"        # BC sample weight (1.0 = plain)
    CALIB = "calib"                        # {"cameras": {cam: intrinsics/distortion/extrinsics}}
    VIDEO_MASK = "video_mask"              # [T_obs] frame validity

    # ── Dataset-seeded: optional Lance columns (present only on some indices) ──
    FSM_ACTION = "fsm_action"                    # lane-change state machine (P7)
    LANE_CHANGE_DIRECTION = "lane_change_direction"  # STRAIGHT / LEFT / RIGHT (P7)
    CLIP_METADATA = "clip_metadata"              # optional per-clip metadata.json

    # ── Processor-produced: 3D obstacle supervision (optional) ──────────────
    OBSTACLES_3D = "obstacles_3d"                # [max_obstacles, 10] (xyz, lwh, wxyz)
    OBSTACLES_MASK = "obstacles_mask"            # [max_obstacles] bool
    OBSTACLE_CLASSES = "obstacle_classes"        # list[str] (padded with "")

    # ── Dataset-seeded or processor-produced: raw decoded slots ──────────────
    RAW_IMAGES = "raw_images"                    # {cam: [T,H,W,3] uint8} (multicam_decode)
    PROCESSED_IMAGES = "processed_images"        # {cam: [T,H,W,3] uint8} (image_preprocess)
    FRAME_TIMESTAMPS_US = "frame_timestamps_us"  # [T_obs] PTS stamps in us (multicam_decode)
    RAW_GT_TRAJECTORY = "raw_gt_trajectory"            # [T_pred, D_action]
    RAW_TRAJECTORY_VALID_MASK = "raw_trajectory_valid_mask"  # [T_pred]

    # ── Processor-produced: vision grid metadata (chain-internal, P6) ────────
    # Deliberately NOT ``image_grid_thw``: that contract key is mutually exclusive
    # with ``pixel_values_by_cam`` in collate, while these stay chain-internal.
    IMAGE_GRID_THW_BY_CAM = "image_grid_thw_by_cam"    # {cam: [3] (t, h, w)}
    IMAGE_TOKEN_LEN_BY_CAM = "image_token_len_by_cam"  # {cam: int}

    # ── Processor-produced: e2e-aligned trajectory channels (P3) ─────────────
    TRAJECTORY_DT_S = "trajectory_dt_s"                # nominal grid step (seconds)
    FUTURE_TRAJECTORY = "future_trajectory"            # [T_pred, 2] ego xy
    FUTURE_TRAJECTORY_YAW = "future_trajectory_yaw"    # [T_pred, 1]
    FUTURE_TRAJECTORY_VXVY = "future_trajectory_vxvy"  # [T_pred, 2] (v*cos, v*sin)
    FUTURE_TRAJECTORY_VLON = "future_trajectory_vlon"  # [T_pred, 1] speed magnitude
    FUTURE_TRAJECTORY_ALON = "future_trajectory_alon"  # [T_pred, 1] longitudinal accel
    FUTURE_TRAJECTORY_DYAW = "future_trajectory_dyaw"  # [T_pred, 1] raw yaw rate
    FUTURE_TRAJECTORY_KAPPA = "future_trajectory_kappa"  # [T_pred, 1]
    FUTURE_TRAJECTORY_AXAY = "future_trajectory_axay"  # [T_pred, 2]
    PAST_TRAJECTORY = "past_trajectory"                # [past_len + 1, 2] ego xy
    LOCAL_TRAJECTORY = "local_trajectory"              # [1, 2] current-frame xy
    LOCAL_TRAJECTORY_YAW = "local_trajectory_yaw"      # [1, 1]
    LOCAL_TRAJECTORY_WJD = "local_trajectory_wjd"      # [1, 1] current speed
    LOCAL_TRAJECTORY_ALON = "local_trajectory_alon"    # [1, 1]
    LOCAL_TRAJECTORY_DYAW = "local_trajectory_dyaw"    # [1, 1]
    EGO_CURRENT_STATE = "ego_current_state"            # [6] (x, y, yaw, v, a, dyaw)
    SMOOTHED_EGO_FUTURE = "smoothed_ego_future"        # [T_pred + 1, 18] e2e schema

    # ── Processor-produced: navigation text / geometry (P4 / P5) ─────────────
    NAV_TEXT_STR = "nav_text_str"                      # English instruction text
    NAVI_IMAGE = "navi_image"                          # [1, H, W, 3] uint8 placeholder
    NAVI_IMG_STR = "navi_img_str"                      # prompt snippet for the image
    V2_NAVIGATION = "v2_navigation"                    # [num_points, 2] ego xy
    V2_NAVIGATION_MASK = "v2_navigation_mask"          # [num_points] True = invalid
    V2_STUBS = "v2_stubs"                              # [max_stubs, 5]
    V2_STUBS_MASK = "v2_stubs_mask"                    # [max_stubs] True = padding
    SPEED_LIMIT = "speed_limit"                        # float (m/s)
    SPEED_LIMIT_MASK = "speed_limit_mask"              # bool, True = invalid
    SPEED_LIMIT_STR = "speed_limit_str"                # prompt sentence ("" = none)

    # ── Processor-produced: lane change / static elements (P7 / P8) ──────────
    LANE_CHANGE_STR = "lane_change_str"
    LANE_CHANGE_TYPE = "lane_change_type"              # "ALC" | "NLC" | ""
    LANE_CHANGE_REMAINING_SECONDS = "lane_change_remaining_seconds"
    MASK_NAVIGATION = "mask_navigation"                # [1] bool, slot 0 = ALC mask
    STATIC_ELEM = "static_elem"                        # {lane_lines, lane_lines_mask}

    # ── Processor-produced: processed tensors (→ PipelineContext) ────────────
    PROMPT_TEMPLATE = "prompt_template"                # placeholder template (P9)
    PIXEL_VALUES = "pixel_values"                # wam_canvas / qwen_vl_patch
    PIXEL_VALUES_BY_CAM = "pixel_values_by_cam"  # standard_tensor {cam: tensor}
    IMAGE_GRID_THW = "image_grid_thw"            # qwen_vl_patch [N, 3]
    PROMPT = "prompt"                            # raw string (WAM) or None (VLA)
    INPUT_IDS = "input_ids"                      # VLA token path
    ATTENTION_MASK = "attention_mask"
    VLM_LABELS = "vlm_labels"
    EGO_STATE_TENSOR = "ego_state_tensor"        # [T_hist, D_enc]
    EGO_STATE_MASK = "ego_state_mask"
    GT_TRAJECTORY_NORM = "gt_trajectory_norm"    # [T_pred, D_action]
    TRAJECTORY_MASK = "trajectory_mask"
