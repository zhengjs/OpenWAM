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
    CALIB = "calib"                        # {cam: intrinsics/extrinsics}
    VIDEO_MASK = "video_mask"              # [T_obs] frame validity

    # ── Dataset-seeded or processor-produced: raw decoded slots ──────────────
    RAW_IMAGES = "raw_images"                    # {cam: [T,H,W,3] uint8} (multicam_decode)
    RAW_EGO_HISTORY = "raw_ego_history"          # [T_hist, D_state] (topic_sync)
    FRAME_TIMESTAMPS_NS = "frame_timestamps_ns"  # [T_obs] PTS stamps (multicam_decode)
    RAW_GT_TRAJECTORY = "raw_gt_trajectory"            # [T_pred, D_action]
    RAW_TRAJECTORY_VALID_MASK = "raw_trajectory_valid_mask"  # [T_pred]

    # ── Processor-produced: processed tensors (→ PipelineContext) ────────────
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
