"""Reusable Track B ingestion: raw_clips/ -> <name>.lance + dataset_statistics.json.

Per clip and per anchor timestamp (all timestamps in int64 microseconds ``us``):
1. matches each camera's nearest MP4 frame to the anchor;
2. reads unified ``topics/ego_state.parquet`` once to:
   - extract local ego-frame state ``[dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate]``
     for ``dataset_statistics.json["ego_state"]`` (``D_state = 6``);
   - project world poses over the future horizon -> ``gt_future_traj_ego``
     ``[T_pred, 3]`` (dx, dy, dyaw) + ``valid_mask`` ``[T_pred]``;
3. folds ``topics/navigation.parquet`` into ``nav_instruction`` / ``cot_text``;
4. writes ``dataset_statistics.json`` and (when ``write_lance=True``) ``<name>.lance``.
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
    "nearest_rows",
    "gt_future_traj_ego",
    "extract_local_ego_state",
    "nearest_instruction",
    "merge_stats",
    "finalize_stats",
    "TRAJ_OVERFLOW_POLICIES",
]

STAT_KEYS = ("min", "max", "q01", "q99", "mean", "std")

# Ego-rig future trajectory is always (x, y, yaw).
D_ACTION = 3
# Local ego state is always (dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate).
D_STATE = 6

TRAJ_OVERFLOW_POLICIES = ("mask", "zero_fill", "nearest", "error")


def match_cam_frames(pts_us: np.ndarray, anchor_us: np.ndarray, tol_us: int) -> np.ndarray:
    """Nearest frame index per anchor; raises LookupError beyond ``tol_us``."""
    idx = np.searchsorted(pts_us, anchor_us)
    idx = np.clip(idx, 1, len(pts_us) - 1)
    left, right = pts_us[idx - 1], pts_us[idx]
    choose_left = (anchor_us - left) <= (right - anchor_us)
    nearest = np.where(choose_left, idx - 1, idx)
    dist_us = np.abs(pts_us[nearest] - anchor_us)
    bad = dist_us > tol_us
    if bad.any():
        raise LookupError(f"{int(bad.sum())} anchors exceed frame tolerance ({tol_us}us)")
    return nearest


def nearest_rows(times_us: np.ndarray, query_us: np.ndarray):
    """True nearest row per query -> ``(indices, |distance| in us)``."""
    if len(times_us) == 1:
        idx = np.zeros(len(query_us), dtype=np.int64)
    else:
        pos = np.clip(np.searchsorted(times_us, query_us), 1, len(times_us) - 1)
        left, right = times_us[pos - 1], times_us[pos]
        idx = np.where((query_us - left) <= (right - query_us), pos - 1, pos)
    return idx, np.abs(times_us[idx] - query_us)


def extract_local_ego_state(
    ts_us: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    speed: np.ndarray,
    a_lon: np.ndarray,
    yaw_rate: np.ndarray,
    query_us: np.ndarray,
    anchor_us: int,
) -> np.ndarray:
    """Sample ego_state at ``query_us`` and project pose into ``anchor_us``'s ego frame.

    Returns ``[len(query_us), 6]`` float32:
    ``[dx_ego, dy_ego, dyaw, speed, a_lon, yaw_rate]``.
    """
    ref_i = int(nearest_rows(ts_us, np.array([anchor_us], dtype=np.int64))[0][0])
    j, _ = nearest_rows(ts_us, query_us)

    x0, y0, th0 = float(x[ref_i]), float(y[ref_i]), float(yaw[ref_i])
    dx = x[j] - x0
    dy = y[j] - y0
    c, s = np.cos(th0), np.sin(th0)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    dyaw = np.arctan2(np.sin(yaw[j] - th0), np.cos(yaw[j] - th0))

    return np.stack(
        [ex, ey, dyaw, speed[j], a_lon[j], yaw_rate[j]],
        axis=1,
    ).astype(np.float32)


def gt_future_traj_ego(
    loc_ts_us: np.ndarray,
    xy: np.ndarray,
    yaw: np.ndarray,
    anchor_i: int,
    anchor_us: int,
    dt_us: int,
    t_pred: int,
    *,
    max_gap_us: Optional[int] = None,
    overflow: str = "mask",
) -> tuple:
    """World poses -> ego-rig future trajectory ``[T_pred, 3]`` (dx, dy, dyaw).

    ``valid`` is always a *prefix* of the horizon: with ``overflow="mask"`` the first
    grid step whose nearest ego_state row is farther than ``max_gap_us`` ends the
    horizon. A gap in the ego_state rows makes every later row a discontinuous
    jump (and a huge spurious ``a_lon``), so steps after a gap are never valid.
    """
    if overflow not in TRAJ_OVERFLOW_POLICIES:
        raise ValueError(
            f"gt_future_traj_ego: unknown overflow={overflow!r}; expected {TRAJ_OVERFLOW_POLICIES}"
        )
    future_us = anchor_us + dt_us * np.arange(1, t_pred + 1, dtype=np.int64)
    j, gap = nearest_rows(loc_ts_us, future_us)
    valid = (future_us <= loc_ts_us[-1]).astype(np.int8)

    x0, y0, th0 = xy[anchor_i, 0], xy[anchor_i, 1], yaw[anchor_i]
    dx = xy[j, 0] - x0
    dy = xy[j, 1] - y0
    c, s = np.cos(th0), np.sin(th0)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    dyaw = np.arctan2(np.sin(yaw[j] - th0), np.cos(yaw[j] - th0))
    traj = np.stack([ex, ey, dyaw], axis=1).astype(np.float32)
    traj = traj * valid[:, None]

    if max_gap_us is not None and overflow != "nearest":
        bad = gap > max_gap_us
        if bad.any():
            if overflow == "error":
                raise ValueError(
                    f"gt_future_traj_ego: ego_state gap {int(gap[bad].max()) / 1e6:.3f}s exceeds "
                    f"max_gap {max_gap_us / 1e6:.3f}s at {int(bad.sum())} steps"
                )
            if overflow == "zero_fill":
                traj = traj.copy()
                traj[bad] = 0.0
            else:
                valid[bad] = 0
                valid = np.cumsum(valid == 0) == 0  # prefix: nothing after the first gap
                valid = valid.astype(np.int8)
                traj = traj * valid[:, None]
    return traj, valid


def nearest_instruction(nav_ts_us: np.ndarray, texts: list, cots: list, anchor_us: int):
    """Instruction in force at the anchor = last row at/before it ("" if none)."""
    k = int(np.searchsorted(nav_ts_us, anchor_us, side="right")) - 1
    if k < 0:
        return "", None
    return texts[k], (cots[k] if cots[k] else None)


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
        stacked = np.stack(acc[k], axis=0)
        if k in ("min", "q01"):
            out[k] = stacked.min(axis=0).tolist()
        elif k in ("max", "q99"):
            out[k] = stacked.max(axis=0).tolist()
        else:
            out[k] = stacked.mean(axis=0).tolist()
    assert len(out["min"]) == dim
    return out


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
    scene_tags: Optional[Sequence[str]] = None,
    stats_mode: str = "q99",
    write_lance: bool = True,
    **_unused,
) -> Dict:
    """Build the Track B Lance index + ``dataset_statistics.json`` over a storage root."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from openwam.dataloader.utils.clip_reader import ClipHandle

    root = Path(storage_root)
    cams = list(cams)
    if not cams:
        raise ValueError("build_driving_index: cams must be a non-empty sequence")
    tags = list(scene_tags or [])
    anchor_start_us = int(anchor_start_us)
    stride_us = int(anchor_stride_us)
    dt_us = int(dt_pred_us)

    rows: List[dict] = []
    ego_acc: dict = {}
    traj_acc: dict = {}
    for clip_dir in sorted((root / "raw_clips").iterdir()):
        if not (clip_dir / "cams").is_dir():
            continue
        handle = ClipHandle(str(clip_dir))
        ref_pts = handle.frame_timestamps_us(cams[0])
        t0, t1 = int(ref_pts[0]), int(ref_pts[-1])
        anchors = np.arange(t0 + anchor_start_us, t1 + 1, stride_us, dtype=np.int64)
        if len(anchors) == 0:
            logger.warning("[ingest] %s: no anchors in [%s, %s]us", clip_dir.name, t0 + anchor_start_us, t1)
            continue

        offsets_by_cam = {}
        skip = False
        for cam in cams:
            pts = ref_pts if cam == cams[0] else handle.frame_timestamps_us(cam)
            try:
                offsets_by_cam[cam] = match_cam_frames(pts, anchors, frame_tol_us)
            except LookupError as e:
                logger.warning("[skip] %s/%s: %s", clip_dir.name, cam, e)
                skip = True
                break
        if skip:
            continue

        table = handle.ego_state
        ts_us = np.asarray(table.column("timestamp_us").to_pylist(), dtype=np.int64)
        order = np.argsort(ts_us)
        ts_us = ts_us[order]
        x = np.asarray(table.column("x").to_pylist(), dtype=np.float64)[order]
        y = np.asarray(table.column("y").to_pylist(), dtype=np.float64)[order]
        yaw = np.asarray(table.column("yaw").to_pylist(), dtype=np.float64)[order]
        speed = np.asarray(table.column("speed").to_pylist(), dtype=np.float64)[order]
        a_lon = np.asarray(table.column("a_lon").to_pylist(), dtype=np.float64)[order]
        yaw_rate = np.asarray(table.column("yaw_rate").to_pylist(), dtype=np.float64)[order]
        xy = np.stack([x, y], axis=1)

        nav_table = (
            pq.read_table(clip_dir / "topics" / "navigation.parquet")
            if (clip_dir / "topics" / "navigation.parquet").is_file()
            else None
        )
        clip_tags = list(tags)
        meta_path = clip_dir / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for t in meta.get("scene_tags") or []:
                if t not in clip_tags:
                    clip_tags.append(t)

        for ai, anchor_us in enumerate(anchors):
            anchor_i = int(anchor_us)
            query = np.array([anchor_i - (t_hist - 1) * stride_us], dtype=np.int64)
            ego_at = extract_local_ego_state(
                ts_us, x, y, yaw, speed, a_lon, yaw_rate, query, anchor_i
            )
            merge_stats(ego_acc, ego_at)

            nav_instr, cot = "", None
            if nav_table is not None:
                nav_ts = np.asarray(nav_table.column("timestamp_us").to_pylist(), dtype=np.int64)
                texts = nav_table.column("instruction").to_pylist()
                cots = (
                    nav_table.column("cot_text").to_pylist()
                    if "cot_text" in nav_table.column_names
                    else [""] * len(nav_ts)
                )
                nav_instr, cot = nearest_instruction(nav_ts, texts, cots, anchor_i)

            ref_i = int(np.clip(np.searchsorted(ts_us, anchor_i), 0, len(ts_us) - 1))
            traj, valid = gt_future_traj_ego(ts_us, xy, yaw, ref_i, anchor_i, dt_us, t_pred)
            merge_stats(traj_acc, traj)

            rows.append({
                "sample_id": f"{clip_dir.name}_{anchor_i}",
                "clip_uri": str(clip_dir),
                "anchor_timestamp_us": anchor_i,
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

    stats = {
        "mode": stats_mode,
        "ego_state": finalize_stats(ego_acc, D_STATE),
        "trajectory": finalize_stats(traj_acc, D_ACTION),
        "T_hist": t_hist,
        "D_state": D_STATE,
        "T_pred": t_pred,
        "D_action": D_ACTION,
    }
    stats_path = root / "dataset_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("[stats] %s: D_state=%s D_action=%s T_hist=%s T_pred=%s", stats_path, D_STATE, D_ACTION, t_hist, t_pred)

    lance_uri = None
    if write_lance:
        import lance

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
        lance.write_dataset(table, lance_uri, mode="overwrite")
        logger.info("[lance] %s: %s rows", lance_uri, len(rows))

    return {"rows": rows, "stats": stats, "stats_path": str(stats_path), "lance_uri": lance_uri}
