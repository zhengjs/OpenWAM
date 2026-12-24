"""Synthetic Track B storage builder: the dummy-data source of truth.

``build_synthetic_clip`` writes the exact on-disk layout ``ClipReader``
consumes (``cams/<cam>.mp4`` + ``topics/*.parquet`` + ``calib.json``) as ONE
deterministic 30s @ 10 Hz, 7-camera surround clip (realistic front > side >
rear per-cam resolutions). Topic timelines are aligned to the ACTUAL video PTS
and span the full clip so the real ingest (``utils/ingest.build_driving_index``)
projects a non-degenerate ego-frame future trajectory and computes genuine
``dataset_statistics.json`` — the dummy no longer ships hand-written stats.
Originally a test fixture (``tests/integration/conftest_driving.py``), promoted
here so production-side dummy tooling (``dataset/driving/dummy_dataset.py``,
``scripts/tools/smoke_test.py``) and tests share one builder.
"""

import json
from pathlib import Path

import numpy as np

__all__ = ["build_synthetic_clip", "CAMERA_LAYOUT", "CAMERA_RESOLUTIONS"]

# Realistic 7-camera surround layout (spec_data_zh.md §4.4: "~7 surround cams;
# per-cam resolution hierarchy front > side > rear"). Values are ``[H, W]`` —
# the same convention as the ``per_cam_resolution`` config — and every side is a
# multiple of ``patch_size * merge_size`` (32), so the visual path never needs
# odd padding.
CAMERA_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "cam_front": (512, 1024),        # front
    "cam_front_tele": (512, 896),    # front telephoto
    "cam_front_left": (384, 512),    # front-left
    "cam_front_right": (384, 512),   # front-right
    "cam_rear_left": (256, 384),     # rear-left
    "cam_rear_right": (256, 384),    # rear-right
    "cam_rear": (128, 256),          # rear
}
from openwam.utils.constant import CAM_ORDER

CAMERA_LAYOUT: tuple[str, ...] = CAM_ORDER

# Deterministic per-cam base color so decoded frames are distinguishable per
# camera without shipping real imagery (flat fill keeps the H.264 encode cheap).
_CAM_BASE_COLOR: dict[str, tuple[int, int, int]] = {
    "cam_front": (72, 200, 96),
    "cam_front_tele": (214, 96, 60),
    "cam_front_left": (64, 96, 214),
    "cam_front_right": (214, 196, 64),
    "cam_rear_left": (196, 72, 196),
    "cam_rear_right": (72, 196, 196),
    "cam_rear": (160, 160, 160),
}


def build_synthetic_clip(root: Path, n_frames: int = 300, fps: int = 10) -> dict:
    """Create ``<root>/raw_clips/clipA`` with the production 7-camera surround
    layout (``CAMERA_LAYOUT`` at per-cam ``CAMERA_RESOLUTIONS`` ``[H, W]``), an
    ``n_frames``-long ``fps``-Hz clip (default 300f @ 10fps = 30s) of
    deterministic per-cam color ramps, 1 kHz ego_motion (speed / yaw_rate /
    yaw_quat), 10 Hz localization (straight cruise with a slight lateral/heading
    wiggle so the projected future trajectory is non-degenerate), and a
    navigation topic. Returns ``{"root", "clip", "ts", "t0"}`` where ``ts`` is
    the ego_motion timestamp array (ns)."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    cams = CAMERA_LAYOUT
    clip = root / "raw_clips" / "clipA"
    (clip / "cams").mkdir(parents=True, exist_ok=True)
    (clip / "topics").mkdir(parents=True, exist_ok=True)

    n = int(n_frames)
    for cam in cams:
        h, w = CAMERA_RESOLUTIONS[cam]
        r0, g0, b0 = _CAM_BASE_COLOR[cam]
        container = av.open(str(clip / "cams" / f"{cam}.mp4"), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "28", "preset": "ultrafast"}  # flat synthetic frames: cheap encode
        for i in range(n):
            shade = 0.35 + 0.65 * (i / max(1, n - 1))  # temporal brightness ramp
            frame = np.empty((h, w, 3), dtype=np.uint8)
            frame[:, :, 0] = int(r0 * shade)
            frame[:, :, 1] = int(g0 * shade)
            frame[:, :, 2] = int(b0 * shade)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()

    # Align the topic timeline to the ACTUAL video PTS timeline in microseconds.
    probe = av.open(str(clip / "cams" / "cam_front.mp4"))
    vstream = probe.streams.video[0]
    pts_us = np.round(
        np.asarray([f.pts for f in probe.decode(vstream)], dtype=np.float64) * float(vstream.time_base) * 1e6
    ).astype(np.int64)
    probe.close()
    t0 = int(pts_us[0])
    duration_us = int(pts_us[-1] - pts_us[0])

    # Unified ego_state.parquet: 100 Hz spanning the clip PLUS a 1s margin so
    # the LAST keyframe's full future horizon stays inside the table.
    step_us = 10_000
    span_us = duration_us + 1_000_000
    ts_us = t0 + np.arange(0, span_us + step_us, step_us, dtype=np.int64)
    t_sec = (ts_us - t0) / 1e6
    x = 8.0 * t_sec
    y = 0.5 * np.sin(0.2 * t_sec)
    yaw = 0.03 * np.sin(0.2 * t_sec)
    vx = np.full(len(ts_us), 8.0, dtype=np.float32)
    vy = (0.1 * np.cos(0.2 * t_sec)).astype(np.float32)
    vz = np.zeros(len(ts_us), dtype=np.float32)
    speed = np.hypot(vx, vy).astype(np.float32)
    ax = np.zeros(len(ts_us), dtype=np.float32)
    ay = (-0.02 * np.sin(0.2 * t_sec)).astype(np.float32)
    az = np.zeros(len(ts_us), dtype=np.float32)
    a_lon = np.zeros(len(ts_us), dtype=np.float32)
    yaw_rate = (0.006 * np.cos(0.2 * t_sec)).astype(np.float32)
    curv = (yaw_rate / np.maximum(1.0, speed)).astype(np.float32)
    qw = np.cos(yaw / 2.0).astype(np.float32)
    qx = np.zeros(len(ts_us), dtype=np.float32)
    qy = np.zeros(len(ts_us), dtype=np.float32)
    qz = np.sin(yaw / 2.0).astype(np.float32)
    pq.write_table(
        pa.table({
            "timestamp_us": ts_us.tolist(),
            "x": x.tolist(),
            "y": y.tolist(),
            "z": np.zeros(len(ts_us)).tolist(),
            "qw": qw.tolist(),
            "qx": qx.tolist(),
            "qy": qy.tolist(),
            "qz": qz.tolist(),
            "yaw": yaw.tolist(),
            "vx": vx.tolist(),
            "vy": vy.tolist(),
            "vz": vz.tolist(),
            "speed": speed.tolist(),
            "ax": ax.tolist(),
            "ay": ay.tolist(),
            "az": az.tolist(),
            "a_lon": a_lon.tolist(),
            "yaw_rate": yaw_rate.tolist(),
            "curvature": curv.tolist(),
        }),
        str(clip / "topics" / "ego_state.parquet"),
    )

    # navigation: two instructions covering the timeline (nearest-in-force fold).
    mid_us = t0 + duration_us // 2
    pq.write_table(pa.table({
        "timestamp_us": [t0, int(mid_us)],
        "instruction": ["go straight", "merge onto the highway"],
        "cot_text": ["", "check mirrors, signal, then merge"],
    }), str(clip / "topics" / "navigation.parquet"))

    calib = {"cameras": {}}
    for cam in cams:
        h, w = CAMERA_RESOLUTIONS[cam]
        calib["cameras"][cam] = {
            # fx=fy≈width (≈53° HFOV), principal point at the frame center.
            "intrinsics": [[float(w), 0.0, w / 2], [0.0, float(h), h / 2], [0.0, 0.0, 1.0]],
            # Synthetic pinhole render: no lens distortion (k1, k2, p1, p2, k3).
            "distortion": [0.0] * 5,
            "extrinsics": np.eye(4).tolist(),
        }
    (clip / "calib.json").write_text(json.dumps(calib), encoding="utf-8")

    return {"root": root, "clip": clip, "ts": ts_us, "t0": t0}
