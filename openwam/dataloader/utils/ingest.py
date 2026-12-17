"""Reusable Track B ingestion: raw_clips/ -> <name>.lance + dataset_statistics.json
(spec_data_zh.md §4 / §2).

This is the importable core of ``tools/ingest_lance.py`` (which is now a thin
CLI wrapper) so production ingest and the synthetic ``DummyDrivingDataset``
share ONE code path. Per clip and per anchor timestamp it:

1. matches each camera's nearest MP4 frame to the anchor. The Lance index
   stores ONLY the current keyframe index per camera (``cam_frame_offsets[cam]
   = [current_idx]``); the observation/history window is derived downstream by
   ``VideoDecodeProcessor.history_offsets`` (a preprocessor config), not baked
   into the index;
2. projects ``topics/localization.parquet`` world poses into the ego rig over
   the future horizon → ``gt_future_traj_ego`` ``[T_pred, D_action]`` (x, y,
   yaw) plus ``valid_mask`` ``[T_pred]``;
3. folds ``topics/navigation.parquet`` into ``nav_instruction`` / ``cot_text``;
4. accumulates per-column statistics (on the topic_sync-compatible state
   layout, i.e. AFTER optional quat→rot6d conversion) → ``dataset_statistics.json``;
5. when ``write_lance`` is True, writes the fixed Lance schema (§4.3).

``lance`` is only imported for the final write — ``write_lance=False`` runs
steps 1-4 and returns the rows/stats, so the geometry/sync logic is verifiable
on hosts without lance.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "build_driving_index",
    "match_cam_frames",
    "gt_future_traj_ego",
    "nearest_instruction",
    "merge_stats",
    "finalize_stats",
]

STAT_KEYS = ("min", "max", "q01", "q99", "mean", "std")

# The ego-rig future trajectory is always (x, y, yaw).
D_ACTION = 3

# Gate policies for ``gt_future_traj_ego`` when ``max_gap_ns`` is given.
_TRAJ_OVERFLOW_POLICIES = ("mask", "zero_fill", "nearest", "error")


# ---------------------------------------------------------------- anchors ----


def match_cam_frames(pts_ns: np.ndarray, anchor_ns: np.ndarray, tol_us: int) -> np.ndarray:
    """Nearest frame index per anchor; raises LookupError beyond ``tol_us``."""
    idx = np.searchsorted(pts_ns, anchor_ns)
    idx = np.clip(idx, 1, len(pts_ns) - 1)
    left, right = pts_ns[idx - 1], pts_ns[idx]
    choose_left = (anchor_ns - left) <= (right - anchor_ns)
    nearest = np.where(choose_left, idx - 1, idx)
    dist_us = np.abs(pts_ns[nearest] - anchor_ns) / 1000
    bad = dist_us > tol_us
    if bad.any():
        raise LookupError(f"{int(bad.sum())} anchors exceed frame tolerance ({tol_us}us)")
    return nearest


# ------------------------------------------------------ gt trajectory (ego) ----


def gt_future_traj_ego(loc_ts: np.ndarray, xy: np.ndarray, yaw: np.ndarray,
                       anchor_i: int, anchor_ns: int, dt_ns: int, t_pred: int,
                       *, max_gap_ns: Optional[int] = None, overflow: str = "mask") -> tuple:
    """World poses → ego-rig future trajectory ``[T_pred, 3]`` (dx, dy, dyaw).

    Returns ``(traj, valid_mask)``; steps beyond the localization horizon are
    marked invalid (mask 0) with the last valid value held.

    ``max_gap_ns`` gates the steps whose matched localization row is farther than
    the threshold (``None`` = horizon-only, the ingest default): ``mask`` marks
    them invalid + zeroed, ``zero_fill`` zeroes the values and keeps the horizon
    mask, ``nearest`` skips the gate, ``error`` raises. The gate runs on the same
    ``j`` the lookup used, so callers never recompute the matching.
    """
    if overflow not in _TRAJ_OVERFLOW_POLICIES:
        raise ValueError(
            f"gt_future_traj_ego: unknown overflow={overflow!r}; expected {_TRAJ_OVERFLOW_POLICIES}"
        )
    future_ts = anchor_ns + dt_ns * np.arange(1, t_pred + 1, dtype=np.int64)
    j = np.clip(np.searchsorted(loc_ts, future_ts), 0, len(loc_ts) - 1)
    valid = (future_ts <= loc_ts[-1]).astype(np.int8)

    x0, y0, th0 = xy[anchor_i, 0], xy[anchor_i, 1], yaw[anchor_i]
    dx = xy[j, 0] - x0
    dy = xy[j, 1] - y0
    # Rotate world delta into the anchor's ego frame: R(-yaw0) @ [dx, dy].
    c, s = np.cos(th0), np.sin(th0)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    traj = np.stack([ex, ey, yaw[j] - th0], axis=1).astype(np.float32)
    traj = traj * valid[:, None]  # hold-last semantics: invalid steps zeroed

    if max_gap_ns is not None and overflow != "nearest":
        gap = np.abs(loc_ts[j] - future_ts)
        bad = gap > max_gap_ns
        if bad.any():
            if overflow == "error":
                raise ValueError(
                    f"gt_future_traj_ego: localization gap {int(gap[bad].max()) / 1e9:.3f}s exceeds "
                    f"max_gap {max_gap_ns / 1e9:.3f}s at {int(bad.sum())} steps"
                )
            if overflow == "zero_fill":
                traj = traj.copy()
                traj[bad] = 0.0
            else:  # "mask": invalid + zeroed, like the beyond-horizon steps
                valid = valid.copy()
                valid[bad] = 0
                traj = traj * valid[:, None]
    return traj, valid


def nearest_instruction(nav_ts: np.ndarray, texts: list, cots: list, anchor_ns: int):
    """Instruction in force at the anchor = last row at/before it ("" if none)."""
    k = int(np.searchsorted(nav_ts, anchor_ns, side="right")) - 1
    if k < 0:
        return "", None
    return texts[k], (cots[k] if cots[k] else None)


# ------------------------------------------------------------------ stats ----


def merge_stats(acc: dict, arr: np.ndarray) -> None:
    for k, v in _vec_stats(arr).items():
        acc.setdefault(k, []).append(v)


def _vec_stats(arr: np.ndarray) -> dict:
    return {
        "min": arr.min(axis=0),
        "max": arr.max(axis=0),
        "q01": np.quantile(arr, 0.01, axis=0),
        "q99": np.quantile(arr, 0.99, axis=0),
        "mean": arr.mean(axis=0),
        "std": arr.std(axis=0),
    }


def finalize_stats(acc: dict, dim: int) -> dict:
    out = {}
    for k in STAT_KEYS:
        stacked = np.stack(acc[k], axis=0)  # [n_anchors, dim]
        if k in ("min", "q01"):
            out[k] = stacked.min(axis=0).tolist()
        elif k in ("max", "q99"):
            out[k] = stacked.max(axis=0).tolist()
        else:  # mean/std over anchors weighted equally (per-clip aggregates)
            out[k] = stacked.mean(axis=0).tolist()
    assert len(out["min"]) == dim
    return out


# ------------------------------------------------------------------ index ----


def build_driving_index(
    storage_root,
    dataset_name: str,
    cams: Sequence[str],
    *,
    anchor_start_us: int = 0,
    anchor_stride_us: int = 500_000,
    t_pred: int = 40,
    t_hist: int = 1,
    dt_pred_us: int = 100_000,
    frame_tol_us: int = 10_000,
    rot6d_source: Optional[str] = None,
    interp: str = "nearest",
    rotation_columns: Optional[Dict[str, str]] = None,
    scene_tags: Optional[Sequence[str]] = None,
    stats_mode: str = "q99",
    write_lance: bool = True,
) -> Dict:
    """Build the Track B Lance index + ``dataset_statistics.json`` over a storage root.

    Walks every ``<storage_root>/raw_clips/<clip_id>/``: lays the anchor grid on the
    reference camera's PTS timeline, matches each camera's nearest MP4 frame to it,
    and per anchor samples the ego state (same rules as the runtime ``topic_sync``),
    folds the navigation instruction in force and projects the future ego-rig
    trajectory. Anchors become one Lance row each and their values are aggregated
    into ``dataset_statistics.json``.

    Args:
        storage_root: directory containing ``raw_clips/<clip_id>/``.
        dataset_name: index name → ``<root>/lance_indices/<dataset_name>.lance``.
        cams: camera names to index (first = PTS/anchor reference).
        anchor_start_us: offset of the FIRST anchor from the clip start. With a
            30s clip, ``anchor_start_us=3e6`` + ``anchor_stride_us=7e6`` yields
            exactly the 3/10/17/24s keyframes (4 rows per clip).
        anchor_stride_us: spacing between anchors.
        t_pred / dt_pred_us: future-trajectory horizon (steps) and stride. The
            GT width is ``t_pred * D_ACTION``.
        t_hist: ego-state history length recorded in the stats metadata; also
            shifts the ego-stats sampling back by ``(t_hist-1)*anchor_stride``.
        frame_tol_us: per-camera anchor→frame matching tolerance.
        rot6d_source: ego_motion quaternion column converted to rot6d for the
            stats layout (must match the runtime ``topic_sync.rot6d_source``).
        interp: ``nearest`` | ``linear`` sampling of the ego state (must match
            the runtime ``topic_sync.interp``).
        rotation_columns: ``{column: format}`` rotation columns, formats from
            ``poses.ROTATION_INTERPOLATORS``; ``rot6d_source`` implies
            ``quat_wxyz`` when not declared here.
        scene_tags: tags stamped on every row.
        stats_mode: ``q99`` | ``min_max`` | ``mean_std``.
        write_lance: when False, run steps 1-4 and skip the ``lance`` write
            (host has no lance package); stats are still written.

    Returns:
        ``{"rows", "stats", "stats_path", "lance_uri"}`` — the index rows (one per
        anchor), the stats dict, where it was written, and the index path
        (``lance_uri`` is None when ``write_lance`` is False).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from openwam.dataloader.utils.clip_reader import ClipHandle
    from openwam.dataloader.utils.poses import (
        INTERP_MODES,
        interpolate_rows,
        quat_wxyz_to_rot6d,
        resolve_rotation_blocks,
    )

    # --- setup: validate, resolve rotation columns, convert us -> ns -----------
    root = Path(storage_root)
    cams = list(cams)
    if not cams:
        raise ValueError("build_driving_index: cams must be a non-empty sequence")
    if interp not in INTERP_MODES:
        raise ValueError(f"build_driving_index: unknown interp={interp!r}; expected {INTERP_MODES}")
    rot_columns = dict(rotation_columns or {})
    if rot6d_source:
        rot_columns.setdefault(rot6d_source, "quat_wxyz")
    tags = list(scene_tags or [])
    anchor_start_ns = int(anchor_start_us) * 1000
    stride_ns = int(anchor_stride_us) * 1000
    dt_ns = int(dt_pred_us) * 1000

    rows: List[dict] = []
    ego_acc: dict = {}
    traj_acc: dict = {}
    d_state = 0
    for clip_dir in sorted((root / "raw_clips").iterdir()):
        # --- per clip: anchors from the reference camera's PTS timeline ---------
        if not (clip_dir / "cams").is_dir():
            continue
        handle = ClipHandle(str(clip_dir))
        ref_pts = handle.frame_timestamps_ns(cams[0])
        t0, t1 = int(ref_pts[0]), int(ref_pts[-1])
        # Anchors start ``anchor_start_us`` into the clip (not at frame 0) so the
        # first keyframe already has room for the decoder's history window.
        anchors = np.arange(t0 + anchor_start_ns, t1 + 1, stride_ns, dtype=np.int64)
        if len(anchors) == 0:
            logger.warning("[ingest] %s: no anchors in [%s, %s]ns", clip_dir.name, t0 + anchor_start_ns, t1)
            continue

        # --- nearest MP4 frame per camera; skip the clip on a tolerance miss ----
        offsets_by_cam = {}
        skip = False
        for cam in cams:
            pts = ref_pts if cam == cams[0] else handle.frame_timestamps_ns(cam)
            try:
                offsets_by_cam[cam] = match_cam_frames(pts, anchors, frame_tol_us)
            except LookupError as e:
                logger.warning("[skip] %s/%s: %s", clip_dir.name, cam, e)
                skip = True
                break
        if skip:
            continue

        # --- ego_motion: time-sorted state table + rotation column blocks -------
        table = handle.ego_motion
        ts = np.asarray(table.column("timestamp_ns").to_pylist(), dtype=np.int64)
        order = np.argsort(ts)
        ts = ts[order]
        state_cols = [c for c in table.column_names if c != "timestamp_ns"]
        col_blocks, widths = [], []
        for c in state_cols:
            arr = np.asarray(table.column(c).to_pylist(), dtype=np.float32)[order]
            if arr.ndim == 1:
                arr = arr[:, None]
            widths.append(arr.shape[1])
            col_blocks.append(arr)
        state = np.concatenate(col_blocks, axis=1)
        rot_blocks = resolve_rotation_blocks(state_cols, widths, rot_columns)
        rot_slice = None
        if rot6d_source:
            k = state_cols.index(rot6d_source)
            start = sum(widths[:k])
            rot_slice = slice(start, start + widths[k])
        d_state = sum(widths)
        if rot_slice is not None:
            d_state += 6 - (rot_slice.stop - rot_slice.start)

        # --- optional topics (absent file -> degraded row) ----------------------
        nav_table = pq.read_table(clip_dir / "topics" / "navigation.parquet") if (
            clip_dir / "topics" / "navigation.parquet").is_file() else None
        loc_table = pq.read_table(clip_dir / "topics" / "localization.parquet") if (
            clip_dir / "topics" / "localization.parquet").is_file() else None
        clip_tags = list(tags)
        meta_path = clip_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for t in meta.get("scene_tags") or []:
                if t not in clip_tags:
                    clip_tags.append(t)

        for ai, anchor_ns in enumerate(anchors):
            # --- ego state at the anchor, same sampling rules as topic_sync -----
            query = np.array([int(anchor_ns) - (t_hist - 1) * stride_ns], dtype=np.int64)
            ego_rows, _ = interpolate_rows(ts, query, state, interp=interp, rot_blocks=rot_blocks)
            ego_at = ego_rows[0]
            if rot_slice is not None:
                ego_at = np.concatenate([ego_at[: rot_slice.start],
                                         quat_wxyz_to_rot6d(ego_at[rot_slice]),
                                         ego_at[rot_slice.stop :]])
            merge_stats(ego_acc, ego_at.reshape(1, -1))

            # --- navigation instruction in force at the anchor ------------------
            nav_instr, cot = "", None
            if nav_table is not None:
                nav_ts = np.asarray(nav_table.column("timestamp_ns").to_pylist(), dtype=np.int64)
                texts = nav_table.column("instruction").to_pylist()
                cots = (nav_table.column("cot_text").to_pylist()
                        if "cot_text" in nav_table.column_names else [""] * len(nav_ts))
                nav_instr, cot = nearest_instruction(nav_ts, texts, cots, int(anchor_ns))

            # --- future ego-rig trajectory projected from world localization -----
            traj = np.zeros((t_pred, D_ACTION), dtype=np.float32)
            valid = np.zeros(t_pred, dtype=np.int8)
            if loc_table is not None:
                loc_ts = np.asarray(loc_table.column("timestamp_ns").to_pylist(), dtype=np.int64)
                lorder = np.argsort(loc_ts)
                loc_ts = loc_ts[lorder]
                xy = np.stack([
                    np.asarray(loc_table.column("x").to_pylist(), dtype=np.float64)[lorder],
                    np.asarray(loc_table.column("y").to_pylist(), dtype=np.float64)[lorder],
                ], axis=1)
                yaw = np.asarray(loc_table.column("yaw").to_pylist(), dtype=np.float64)[lorder]
                ref_i = int(np.clip(np.searchsorted(loc_ts, anchor_ns), 0, len(loc_ts) - 1))
                traj, valid = gt_future_traj_ego(loc_ts, xy, yaw, ref_i, int(anchor_ns), dt_ns, t_pred)
                merge_stats(traj_acc, traj)

            # --- one index row per anchor ----------------------------------------
            rows.append({
                "sample_id": f"{clip_dir.name}_{int(anchor_ns)}",
                "clip_uri": str(clip_dir),
                "anchor_timestamp_us": int(anchor_ns) // 1000,
                # Index stores ONLY the current keyframe index per camera; the
                # history window is derived by the decoder's history_offsets.
                "cam_frame_offsets": {cam: [int(offsets_by_cam[cam][ai])] for cam in cams},
                "nav_instruction": nav_instr,
                "cot_text": cot,
                "scene_tags": clip_tags,
                "sample_weight": 1.0,
                "gt_future_traj_ego": traj.reshape(-1).tolist(),
                "valid_mask": valid.tolist(),
            })

    if not rows:
        raise ValueError(f"build_driving_index: no samples ingested under {root / 'raw_clips'}")

    # --- aggregate the accumulators into dataset_statistics.json ---------------
    stats = {
        "mode": stats_mode,
        "ego_state": finalize_stats(ego_acc, d_state),
        "trajectory": finalize_stats(traj_acc, D_ACTION),
        "T_hist": t_hist, "D_state": d_state,
        "T_pred": t_pred, "D_action": D_ACTION,
    }
    stats_path = root / "dataset_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("[stats] %s: D_state=%s D_action=%s T_hist=%s T_pred=%s",
                stats_path, d_state, D_ACTION, t_hist, t_pred)

    # --- optional Lance write (fixed schema, spec §4.3) ------------------------
    lance_uri = None
    if write_lance:
        import lance

        # spec_data_zh.md §4.3: cam_frame_offsets is logically a
        # map<string, list<int64>>, but Lance's core has no Map type. The spec's
        # sanctioned fallback (§4.3: "退化为固定相机集的 struct") is a
        # fixed-camera-set struct of per-cam list<int64>, generated from the calib
        # camera names. The reader tolerates both — AutoDrivingDataset does
        # dict(row["cam_frame_offsets"]) and a struct row deserializes to a dict.
        cam_offsets_type = pa.struct([pa.field(cam, pa.list_(pa.int64())) for cam in cams])
        schema = pa.schema([
            ("sample_id", pa.string()),
            ("clip_uri", pa.string()),
            ("anchor_timestamp_us", pa.int64()),
            ("cam_frame_offsets", cam_offsets_type),
            ("nav_instruction", pa.string()),
            ("cot_text", pa.string()),
            ("scene_tags", pa.list_(pa.string())),
            ("sample_weight", pa.float32()),
            ("gt_future_traj_ego", pa.list_(pa.float32(), t_pred * D_ACTION)),
            ("valid_mask", pa.list_(pa.int8(), t_pred)),
        ])
        table = pa.Table.from_pylist(rows, schema=schema)
        out_dir = root / "lance_indices"
        out_dir.mkdir(parents=True, exist_ok=True)
        lance_uri = str(out_dir / f"{dataset_name}.lance")
        # ``write_dataset`` is the canonical writer across lance >=0.19 (the old
        # ``write_table`` alias was removed); mode="overwrite" keeps rebuilds
        # idempotent (e.g. DummyDrivingDataset ``force``) when the dir exists.
        lance.write_dataset(table, lance_uri, mode="overwrite")
        logger.info("[lance] %s: %s rows", lance_uri, len(rows))

    return {"rows": rows, "stats": stats, "stats_path": str(stats_path), "lance_uri": lance_uri}
