"""Convert downloaded nvidia/PhysicalAI-Autonomous-Vehicles clips into OpenWAM Track B format.

Reads raw clips from ``--src-dir`` (e.g. ``data/physicalai_av``), builds
``<out_dir>/raw_clips/<clip_id>/`` (symlinking MP4s + writing aligned topics,
calib.json with vehicle_dimensions, and metadata.json), and runs
``openwam.dataloader.utils.ingest.build_driving_index`` to produce
``<out_dir>/lance_indices/<dataset_name>.lance`` and ``dataset_statistics.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from openwam.dataloader.utils.ingest import build_driving_index

CAMERA_MAP: Dict[str, str] = {
    "camera_front_wide_120fov": "cam_front",
    "camera_front_tele_30fov": "cam_front_tele",
    "camera_cross_left_120fov": "cam_front_left",
    "camera_cross_right_120fov": "cam_front_right",
    "camera_rear_left_70fov": "cam_rear_left",
    "camera_rear_right_70fov": "cam_rear_right",
    "camera_rear_tele_30fov": "cam_rear",
}
RAW_CAMERAS = list(CAMERA_MAP.keys())
CANONICAL_CAMERAS = list(CAMERA_MAP.values())


def _quat_xyzw_to_yaw(qx: np.ndarray, qy: np.ndarray, qz: np.ndarray, qw: np.ndarray) -> np.ndarray:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return np.arctan2(siny_cosp, cosy_cosp)


def _quat_xyzw_to_mat4(qx: float, qy: float, qz: float, qw: float, tx: float, ty: float, tz: float) -> List[List[float]]:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), float(tx)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), float(ty)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), float(tz)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _read_zipped_parquet(zip_path: Path, member_name: str) -> Optional[pa.Table]:
    if not zip_path.is_file():
        return None
    with zipfile.ZipFile(zip_path) as zf:
        if member_name not in zf.namelist():
            return None
        with zf.open(member_name) as f:
            return pq.read_table(f)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _load_split_map(src_dir: Path, clip_ids: List[str]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {cid: {} for cid in clip_ids}
    splits_dir = src_dir / "splits"
    if not splits_dir.is_dir():
        return out
    clip_arr = pa.array(clip_ids)
    for pq_path in sorted(splits_dir.glob("*.parquet")):
        tbl = pq.read_table(pq_path)
        if "clip_id" not in tbl.column_names:
            continue
        sub = tbl.filter(pc.is_in(tbl["clip_id"], value_set=clip_arr))
        col = "split" if "split" in sub.column_names else None
        if col is None:
            continue
        for row in sub.to_pylist():
            cid = row["clip_id"]
            if cid in out and row[col] is not None:
                out[cid][pq_path.stem] = str(row[col])
    return out


def convert_clips(src_dir: Path, out_dir: Path, chunk: str = "0000", max_clips: Optional[int] = None) -> List[str]:
    selected_file = src_dir / "selected_clips.txt"
    if selected_file.is_file():
        clip_ids = [line.strip() for line in selected_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        ref_dir = src_dir / "camera" / RAW_CAMERAS[0]
        clip_ids = sorted(p.name.split(".", 1)[0] for p in ref_dir.glob("*.mp4"))
    if max_clips is not None:
        clip_ids = clip_ids[:max_clips]
    if not clip_ids:
        raise ValueError(f"No clips found under {src_dir}")

    clip_arr = pa.array(clip_ids)

    # Load shared tables once, filtered to selected clip_ids.
    nav_all = pq.read_table(src_dir / "navigation" / "navigation.parquet")
    nav_all = nav_all.filter(pc.is_in(nav_all["clip_id"], value_set=clip_arr))

    intr_all = pq.read_table(src_dir / "calibration" / "camera_intrinsics" / f"camera_intrinsics.chunk_{chunk}.parquet")
    ext_all = pq.read_table(src_dir / "calibration" / "sensor_extrinsics" / f"sensor_extrinsics.chunk_{chunk}.parquet")
    vd_all = pq.read_table(src_dir / "calibration" / "vehicle_dimensions" / f"vehicle_dimensions.chunk_{chunk}.parquet")

    dc_path = src_dir / "metadata" / "data_collection.parquet"
    dc_rows: Dict[str, dict] = {}
    if dc_path.is_file():
        dc_tbl = pq.read_table(dc_path)
        dc_sub = dc_tbl.filter(pc.is_in(dc_tbl["clip_id"], value_set=clip_arr))
        dc_rows = {r["clip_id"]: r for r in dc_sub.to_pylist()}

    reason_path = src_dir / "reasoning" / "ood_reasoning.parquet"
    reason_rows: Dict[str, List[dict]] = {}
    if reason_path.is_file():
        r_tbl = pq.read_table(reason_path)
        r_sub = r_tbl.filter(pc.is_in(r_tbl["clip_id"], value_set=clip_arr))
        for r in r_sub.to_pylist():
            reason_rows.setdefault(r["clip_id"], []).append(r)

    split_map = _load_split_map(src_dir, clip_ids)
    ego_zip = src_dir / "labels" / "egomotion" / f"egomotion.chunk_{chunk}.zip"
    obs_zip = src_dir / "labels" / "obstacle.offline" / f"obstacle.offline.chunk_{chunk}.zip"

    converted: List[str] = []
    for cid in clip_ids:
        ref_ts_path = src_dir / "camera" / RAW_CAMERAS[0] / f"{cid}.{RAW_CAMERAS[0]}.timestamps.parquet"
        if not ref_ts_path.is_file():
            continue
        ref_ts_tbl = pq.read_table(ref_ts_path)
        t0_us = int(ref_ts_tbl.column("timestamp")[0].as_py())

        clip_out = out_dir / "raw_clips" / cid
        (clip_out / "cams").mkdir(parents=True, exist_ok=True)
        (clip_out / "topics").mkdir(parents=True, exist_ok=True)

        # 1. Cameras (symlinks to canonical OpenWAM camera names)
        for raw_cam, cam in CAMERA_MAP.items():
            mp4_src = src_dir / "camera" / raw_cam / f"{cid}.{raw_cam}.mp4"
            if not mp4_src.is_file():
                raise FileNotFoundError(f"Missing camera MP4: {mp4_src}")
            _link_or_copy(mp4_src, clip_out / "cams" / f"{cam}.mp4")

        # 2. Unified ego_state.parquet (timestamp_us)
        ego_tbl = _read_zipped_parquet(ego_zip, f"{cid}.egomotion.parquet")
        if ego_tbl is None:
            raise FileNotFoundError(f"Missing {cid}.egomotion.parquet in {ego_zip}")
        ts_raw = np.asarray(ego_tbl.column("timestamp").to_pylist(), dtype=np.int64)
        order = np.argsort(ts_raw)
        ts_us = ts_raw[order] - t0_us
        qx = np.asarray(ego_tbl.column("qx").to_pylist(), dtype=np.float64)[order]
        qy = np.asarray(ego_tbl.column("qy").to_pylist(), dtype=np.float64)[order]
        qz = np.asarray(ego_tbl.column("qz").to_pylist(), dtype=np.float64)[order]
        qw = np.asarray(ego_tbl.column("qw").to_pylist(), dtype=np.float64)[order]
        vx = np.asarray(ego_tbl.column("vx").to_pylist(), dtype=np.float64)[order]
        vy = np.asarray(ego_tbl.column("vy").to_pylist(), dtype=np.float64)[order]
        vz = np.asarray(ego_tbl.column("vz").to_pylist(), dtype=np.float64)[order]
        ax = np.asarray(ego_tbl.column("ax").to_pylist(), dtype=np.float64)[order]
        ay = np.asarray(ego_tbl.column("ay").to_pylist(), dtype=np.float64)[order]
        az = np.asarray(ego_tbl.column("az").to_pylist(), dtype=np.float64)[order]
        curv = np.asarray(ego_tbl.column("curvature").to_pylist(), dtype=np.float64)[order]
        x = np.asarray(ego_tbl.column("x").to_pylist(), dtype=np.float64)[order]
        y = np.asarray(ego_tbl.column("y").to_pylist(), dtype=np.float64)[order]
        z = np.asarray(ego_tbl.column("z").to_pylist(), dtype=np.float64)[order]

        speed = np.hypot(vx, vy)
        yaw = _quat_xyzw_to_yaw(qx, qy, qz, qw)
        yaw_rate = np.gradient(np.unwrap(yaw), ts_us / 1e6)
        a_lon = np.gradient(speed, ts_us / 1e6)

        pq.write_table(
            pa.table({
                "timestamp_us": ts_us.tolist(),
                "x": x.tolist(),
                "y": y.tolist(),
                "z": z.tolist(),
                "qw": qw.astype(np.float32).tolist(),
                "qx": qx.astype(np.float32).tolist(),
                "qy": qy.astype(np.float32).tolist(),
                "qz": qz.astype(np.float32).tolist(),
                "yaw": yaw.tolist(),
                "vx": vx.astype(np.float32).tolist(),
                "vy": vy.astype(np.float32).tolist(),
                "vz": vz.astype(np.float32).tolist(),
                "speed": speed.astype(np.float32).tolist(),
                "ax": ax.astype(np.float32).tolist(),
                "ay": ay.astype(np.float32).tolist(),
                "az": az.astype(np.float32).tolist(),
                "a_lon": a_lon.astype(np.float32).tolist(),
                "yaw_rate": yaw_rate.astype(np.float32).tolist(),
                "curvature": curv.astype(np.float32).tolist(),
            }),
            str(clip_out / "topics" / "ego_state.parquet"),
        )

        # 3. Reasoning (optional OOD CoC events)
        cot_events: List[tuple[int, str]] = []
        if cid in reason_rows:
            r_ts, r_cluster, r_coc, r_feat, r_split = [], [], [], [], []
            for row in reason_rows[cid]:
                for ev in json.loads(row["events"]):
                    ev_us = int(ev["event_start_timestamp"]) - t0_us
                    coc = str(ev.get("coc", ""))
                    r_ts.append(ev_us)
                    r_cluster.append(str(row.get("event_cluster", "")))
                    r_coc.append(coc)
                    r_feat.append(str(row.get("feature", "")))
                    r_split.append(str(row.get("split", "")))
                    cot_events.append((ev_us, coc))
            if r_ts:
                pq.write_table(
                    pa.table({
                        "timestamp_us": r_ts,
                        "event_cluster": r_cluster,
                        "coc": r_coc,
                        "feature": r_feat,
                        "split": r_split,
                    }),
                    str(clip_out / "topics" / "reasoning.parquet"),
                )

        # 4. Navigation
        nav_sub = nav_all.filter(pc.equal(nav_all["clip_id"], cid))
        nav_rows = sorted(nav_sub.to_pylist(), key=lambda r: int(r["timestamp"]))
        if nav_rows:
            nav_ts = [int(r["timestamp"]) - t0_us for r in nav_rows]
            nav_txt = [str(r["nav_text"] or "") for r in nav_rows]
        else:
            nav_ts, nav_txt = [0], [""]
        nav_cot = []
        for t in nav_ts:
            matched = [c for ev_us, c in cot_events if abs(ev_us - t) <= 1_000_000]
            nav_cot.append(matched[0] if matched else "")
        pq.write_table(
            pa.table({
                "timestamp_us": nav_ts,
                "instruction": nav_txt,
                "cot_text": nav_cot,
            }),
            str(clip_out / "topics" / "navigation.parquet"),
        )

        # 5. 3D Obstacles
        obs_tbl = _read_zipped_parquet(obs_zip, f"{cid}.obstacle.offline.parquet")
        if obs_tbl is not None and obs_tbl.num_rows > 0:
            obs_ts_raw = np.asarray(obs_tbl.column("timestamp_us").to_pylist(), dtype=np.int64)
            obs_ts_us = obs_ts_raw - t0_us
            pq.write_table(
                pa.table({
                    "timestamp_us": obs_ts_us.tolist(),
                    "track_id": obs_tbl.column("track_id"),
                    "center_x": obs_tbl.column("center_x"),
                    "center_y": obs_tbl.column("center_y"),
                    "center_z": obs_tbl.column("center_z"),
                    "size_x": obs_tbl.column("size_x"),
                    "size_y": obs_tbl.column("size_y"),
                    "size_z": obs_tbl.column("size_z"),
                    "orientation_w": obs_tbl.column("orientation_w"),
                    "orientation_x": obs_tbl.column("orientation_x"),
                    "orientation_y": obs_tbl.column("orientation_y"),
                    "orientation_z": obs_tbl.column("orientation_z"),
                    "label_class": obs_tbl.column("label_class"),
                    "reference_frame": obs_tbl.column("reference_frame"),
                }),
                str(clip_out / "topics" / "obstacles.parquet"),
            )

        # 6. Calib (cameras + vehicle_dimensions)
        intr_sub = {r["camera_name"]: r for r in intr_all.filter(pc.equal(intr_all["clip_id"], cid)).to_pylist()}
        ext_sub = {r["sensor_name"]: r for r in ext_all.filter(pc.equal(ext_all["clip_id"], cid)).to_pylist()}
        vd_rows = vd_all.filter(pc.equal(vd_all["clip_id"], cid)).to_pylist()
        calib: dict = {"cameras": {}}
        for raw_cam, cam in CAMERA_MAP.items():
            ir = intr_sub[raw_cam]
            er = ext_sub[raw_cam]
            f_eq = float(ir["fw_poly_1"])
            calib["cameras"][cam] = {
                "intrinsics": [[f_eq, 0.0, float(ir["cx"])], [0.0, f_eq, float(ir["cy"])], [0.0, 0.0, 1.0]],
                "distortion": [0.0] * 5,
                "extrinsics": _quat_xyzw_to_mat4(
                    er["qx"], er["qy"], er["qz"], er["qw"], er["x"], er["y"], er["z"]
                ),
            }
        if vd_rows:
            vd = vd_rows[0]
            calib["vehicle_dimensions"] = {
                "length": float(vd["length"]),
                "width": float(vd["width"]),
                "height": float(vd["height"]),
                "rear_axle_to_bbox_center": float(vd["rear_axle_to_bbox_center"]),
                "wheelbase": float(vd["wheelbase"]),
                "track_width": float(vd["track_width"]),
            }
        (clip_out / "calib.json").write_text(json.dumps(calib, indent=2), encoding="utf-8")

        # 7. Metadata + scene_tags
        dc = dc_rows.get(cid, {})
        splits = split_map.get(cid, {})
        scene_tags = []
        if dc.get("country"):
            scene_tags.append(f"country:{dc['country']}")
        if dc.get("platform_class"):
            scene_tags.append(f"platform:{dc['platform_class']}")
        if dc.get("hour_of_day") is not None:
            scene_tags.append(f"hour:{dc['hour_of_day']}")
        for s_name, s_val in splits.items():
            scene_tags.append(f"{s_name}:{s_val}")
        meta = {
            "clip_id": cid,
            "country": dc.get("country"),
            "month": dc.get("month"),
            "hour_of_day": dc.get("hour_of_day"),
            "platform_class": dc.get("platform_class"),
            "radar_config": dc.get("radar_config"),
            "splits": splits,
            "scene_tags": scene_tags,
        }
        (clip_out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        converted.append(cid)

    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PhysicalAI-AV clips into OpenWAM Track B Lance format.")
    parser.add_argument("--src-dir", default="data/physicalai_av")
    parser.add_argument("--out-dir", default="data/physicalai_av_lance")
    parser.add_argument("--dataset-name", default="physicalai_av_v0")
    parser.add_argument("--chunk", default="0000")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--anchor-start-us", type=int, default=3_000_000)
    parser.add_argument("--anchor-stride-us", type=int, default=7_000_000)
    parser.add_argument("--t-pred", type=int, default=60)
    parser.add_argument("--dt-pred-us", type=int, default=100_000)
    parser.add_argument("--frame-tol-us", type=int, default=20_000)
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    converted = convert_clips(src_dir, out_dir, chunk=args.chunk, max_clips=args.max_clips)
    print(f"Converted {len(converted)} clips into {out_dir / 'raw_clips'}")

    res = build_driving_index(
        out_dir,
        args.dataset_name,
        CANONICAL_CAMERAS,
        anchor_start_us=args.anchor_start_us,
        anchor_stride_us=args.anchor_stride_us,
        t_pred=args.t_pred,
        t_hist=1,
        dt_pred_us=args.dt_pred_us,
        frame_tol_us=args.frame_tol_us,
        stats_mode="q99",
        write_lance=True,
    )
    print(f"Lance index written: {res['lance_uri']} ({len(res['rows'])} samples)")
    print(f"Stats written: {res['stats_path']}")


if __name__ == "__main__":
    main()
