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
    "cam_front_tele": (512, 896),    # front telephoto
    "cam_front": (512, 1024),        # front
    "cam_front_left": (384, 512),    # front-left
    "cam_front_right": (384, 512),   # front-right
    "cam_rear_left": (256, 384),     # rear-left
    "cam_rear_right": (256, 384),    # rear-right
    "cam_rear": (128, 256),          # rear
}
CAMERA_LAYOUT: tuple[str, ...] = tuple(CAMERA_RESOLUTIONS)

# Deterministic per-cam base color so decoded frames are distinguishable per
# camera without shipping real imagery (flat fill keeps the H.264 encode cheap).
_CAM_BASE_COLOR: dict[str, tuple[int, int, int]] = {
    "cam_front_tele": (214, 96, 60),
    "cam_front": (72, 200, 96),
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

    # Align the topic timeline to the ACTUAL video PTS timeline (encoders may
    # rescale the timebase).
    probe = av.open(str(clip / "cams" / "cam_front.mp4"))
    vstream = probe.streams.video[0]
    pts_ns = (np.asarray([f.pts for f in probe.decode(vstream)]) * float(vstream.time_base) * 1e9).astype(np.int64)
    probe.close()
    t0 = int(pts_ns[0])
    duration_ns = int(pts_ns[-1] - pts_ns[0])

    # ego_motion: 1 kHz across the clip (speed ramps 0->10 m/s, constant yaw
    # rate, identity heading quaternion -> topic_sync's rot6d block is stable).
    ts = t0 + np.arange(0, duration_ns + 1_000_000, 1_000_000, dtype=np.int64)
    pq.write_table(pa.table({
        "timestamp_ns": ts.tolist(),
        "speed": np.linspace(0, 10, len(ts)).tolist(),
        "yaw_rate": np.full(len(ts), 0.05).tolist(),
        "yaw_quat": [[1.0, 0.0, 0.0, 0.0]] * len(ts),
    }), str(clip / "topics" / "ego_motion.parquet"))

    # localization: 10 Hz spanning the clip PLUS a 1s margin so the LAST
    # keyframe's full future horizon (anchor + t_pred*dt) stays inside the
    # table (valid_mask all 1). Straight cruise at ~8 m/s with a slight lateral
    # and heading wiggle so ingest projects a non-zero, non-degenerate
    # ego-frame trajectory (dy / dyaw columns are not constant).
    loc_step_ns = 100_000_000
    loc_span_ns = duration_ns + 1_000_000_000
    loc_ts = t0 + np.arange(0, loc_span_ns, loc_step_ns, dtype=np.int64)
    t_sec = (loc_ts - t0) / 1e9
    pq.write_table(pa.table({
        "timestamp_ns": loc_ts.tolist(),
        "x": (8.0 * t_sec).tolist(),
        "y": (0.5 * np.sin(0.2 * t_sec)).tolist(),
        "yaw": (0.03 * np.sin(0.2 * t_sec)).tolist(),
    }), str(clip / "topics" / "localization.parquet"))

    # navigation: two instructions covering the timeline (nearest-in-force fold).
    mid_ns = t0 + duration_ns // 2
    pq.write_table(pa.table({
        "timestamp_ns": [t0, int(mid_ns)],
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

    return {"root": root, "clip": clip, "ts": ts, "t0": t0}
