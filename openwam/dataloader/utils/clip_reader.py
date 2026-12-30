"""Clip reader for Track B raw storage (spec_data_zh.md §4.4).

``ClipHandle`` owns ONE clip directory's open resources: ``cams/*.mp4``
(decoder handles, lazy per camera), ``topics/ego_motion.parquet``, and
``calib.json``. ``ClipReader.instance()`` is a per-PROCESS singleton with a
bounded LRU of handles — DataLoader fork workers each get their own copy of
the LRU (file handles are never shared across processes).

decord is NOT a dependency here: decode uses PyAV (``av``), which is already
required by the robot readers. Random access walks from the nearest preceding
keyframe; the common access pattern (``cam_frame_offsets`` are consecutive
indices) decodes each camera at most once per sample.

TODO(video-backend): torchcodec (``VideoDecoder.get_pts``/``get_frames_at``)
is a candidate decode backend — revisit if CPU decode becomes a measured
bottleneck, if decode moves out of fork workers (GPU decode is not fork-safe),
or if ingest precomputes frame mappings for scan-free seeking. Keep PyAV as
the sole backend until then; it must stay regardless for the write path
(remux / synthetic clips).
"""

from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["ClipHandle", "ClipReader"]


class ClipHandle:
    """Open resources for one ``raw_clips/<clip_id>/`` directory (lazy per cam)."""

    def __init__(self, clip_uri: str):
        self.clip_uri = Path(clip_uri)
        if not self.clip_uri.is_dir():
            raise FileNotFoundError(f"ClipHandle: clip directory not found: {self.clip_uri}")
        self._containers: Dict[str, "av.container.InputContainer"] = {}
        self._streams: Dict[str, "av.video.stream.VideoStream"] = {}
        self._frame_ts: Dict[str, np.ndarray] = {}
        self._frame_pts: Dict[str, np.ndarray] = {}
        self._ego_state = None  # lazy parquet
        self._topics: Dict[str, object] = {}  # lazy parquet, None when the file is absent
        self._calib = None  # lazy json

    def close(self) -> None:
        """Close every open PyAV container (idempotent).

        PyAV ``InputContainer`` dealloc does NOT release the decoder's buffers /
        demuxer state when a handle is merely dropped (observed: ~20 MB retained per
        opened container, i.e. ~100 MB per sample when the LRU cycles clips — a
        DataLoader worker then reaches the host OOM in a few dozen steps). An
        explicit ``close()`` returns that memory immediately, so every eviction
        from ``ClipReader`` must go through here.
        """
        for container in self._containers.values():
            try:
                container.close()
            except Exception:  # noqa: BLE001 - best effort teardown
                pass
        self._containers.clear()
        self._streams.clear()

    def __del__(self):
        # Best effort: drop the containers even for handles used outside ClipReader.
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown may already have torn down av
            pass

    # ----- video ---------------------------------------------------------------

    def _open_cam(self, cam: str):
        import av  # local import: module import stays cheap for non-decode workers

        if cam not in self._containers:
            path = self.clip_uri / "cams" / f"{cam}.mp4"
            if not path.is_file():
                raise FileNotFoundError(f"ClipHandle: camera stream not found: {path}")
            container = av.open(str(path))
            self._containers[cam] = container
            self._streams[cam] = container.streams.video[0]
        return self._containers[cam], self._streams[cam]

    def _frame_pts_array(self, cam: str) -> np.ndarray:
        """Sorted per-frame presentation timestamps in stream.time_base units (int64)."""
        cached = self._frame_pts.get(cam)
        if cached is not None:
            return cached
        container, stream = self._open_cam(cam)
        container.seek(0, stream=stream)
        pts_list = [pkt.pts for pkt in container.demux(stream) if pkt.pts is not None]
        pts_list.sort()
        pts_arr = np.asarray(pts_list, dtype=np.int64)
        self._frame_pts[cam] = pts_arr
        return pts_arr

    def read_frames(self, cam: str, indices: Sequence[int]) -> List[np.ndarray]:
        """Decode the given frame indices (HWC uint8, video order = index order).

        Indices need not be consecutive, but MUST be ascending and unique.
        Uses keyframe-based seeking to the GOP preceding ``indices[0]`` and
        falls back to sequential ``seek(0)`` only if any requested frame is
        missed (e.g. missing/duplicate PTS).
        """
        idx_list = [int(i) for i in indices]
        if idx_list != sorted(set(idx_list)):
            raise ValueError(f"ClipHandle.read_frames: indices must be ascending & unique, got {list(indices)}")
        if not idx_list:
            return []

        pts_arr = self._frame_pts_array(cam)
        n_frames = len(pts_arr)
        if idx_list[0] < 0 or idx_list[-1] >= n_frames:
            bad = [i for i in idx_list if i < 0 or i >= n_frames]
            raise IndexError(
                f"ClipHandle: camera {cam!r} of {self.clip_uri} has {n_frames} frames; "
                f"requested out-of-range indices {bad[:5]}"
            )

        container, stream = self._open_cam(cam)
        out: Dict[int, np.ndarray] = {}
        wanted_pts = {int(pts_arr[i]): i for i in idx_list}

        if len(wanted_pts) == len(idx_list):
            min_pts = int(pts_arr[idx_list[0]])
            max_pts = int(pts_arr[idx_list[-1]])
            container.seek(min_pts, stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                pts = frame.pts
                if pts is None:
                    continue
                if pts in wanted_pts:
                    out[wanted_pts[pts]] = frame.to_ndarray(format="rgb24")
                    if len(out) == len(idx_list):
                        break
                if pts >= max_pts:
                    break

        if len(out) < len(idx_list):
            # Fallback to sequential decode from frame 0 if seek missed any frame
            out.clear()
            wanted = set(idx_list)
            max_idx = idx_list[-1]
            container.seek(0, stream=stream)
            last_pos = -1
            for pos, frame in enumerate(container.decode(stream)):
                last_pos = pos
                if pos in wanted:
                    out[pos] = frame.to_ndarray(format="rgb24")
                if pos >= max_idx:
                    break
            missing = sorted(wanted - out.keys())
            if missing:
                raise IndexError(
                    f"ClipHandle: camera {cam!r} of {self.clip_uri} has {last_pos + 1} frames; "
                    f"requested out-of-range indices {missing[:5]}"
                )

        return [out[i] for i in idx_list]

    def frame_timestamps_us(self, cam: str) -> np.ndarray:
        """PTS-derived per-frame timestamps (int64 us); demux-only (no pixel
        decode), cached per camera."""
        cached = self._frame_ts.get(cam)
        if cached is not None:
            return cached
        _, stream = self._open_cam(cam)
        time_base = float(stream.time_base)
        pts_arr = self._frame_pts_array(cam)
        ts = np.round(pts_arr.astype(np.float64) * time_base * 1e6).astype(np.int64)
        self._frame_ts[cam] = ts
        return ts

    # ----- topics / calib --------------------------------------------------------

    @property
    def ego_state(self):
        """``topics/ego_state.parquet`` as a pyarrow Table (read-once, cached)."""
        if self._ego_state is None:
            import pyarrow.parquet as pq

            self._ego_state = pq.read_table(self.clip_uri / "topics" / "ego_state.parquet")
        return self._ego_state

    def _topic(self, name: str):
        """``topics/<name>.parquet`` read-once and cached; ``None`` when absent.

        Optional topics (localization / navigation) are not guaranteed by the
        Track B layout, so a missing file degrades to ``None`` instead of raising
        — the runtime trajectory / navigation processors fall back accordingly.
        """
        if name not in self._topics:
            path = self.clip_uri / "topics" / f"{name}.parquet"
            if not path.is_file():
                self._topics[name] = None
            else:
                import pyarrow.parquet as pq

                self._topics[name] = pq.read_table(path)
        return self._topics[name]

    @property
    def navigation(self):
        """``topics/navigation.parquet`` (timestamp_us, instruction[, cot_text]) or ``None``."""
        return self._topic("navigation")

    @property
    def obstacles(self):
        """``topics/obstacles.parquet`` (3D obstacle boxes) or ``None``."""
        return self._topic("obstacles")

    @property
    def reasoning(self):
        """``topics/reasoning.parquet`` (OOD reasoning events) or ``None``."""
        return self._topic("reasoning")

    @property
    def metadata(self) -> dict | None:
        """``metadata.json`` (collection metadata & splits) or ``None``."""
        if not hasattr(self, "_metadata"):
            path = self.clip_uri / "metadata.json"
            self._metadata = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return self._metadata

    @property
    def calib(self) -> dict:
        """``calib.json`` (read-once, cached): ``{"cameras": {cam: {intrinsics,
        distortion, extrinsics}}}``."""
        if self._calib is None:
            self._calib = json.loads((self.clip_uri / "calib.json").read_text(encoding="utf-8"))
        return self._calib


class ClipReader:
    """Per-process singleton facade with a bounded LRU over ``ClipHandle``s."""

    _instances: Dict[int, "ClipReader"] = {}

    def __init__(self, lru_size: int = 4):
        self._lru_size = max(1, int(lru_size))
        self._cache: "OrderedDict[str, ClipHandle]" = OrderedDict()

    @classmethod
    def instance(cls, lru_size: int = 4) -> "ClipReader":
        """Singleton per OS process (fork workers never share handles)."""
        key = os.getpid()
        if key not in cls._instances:
            cls._instances[key] = cls(lru_size=lru_size)
        return cls._instances[key]

    def handle(self, clip_uri: str) -> ClipHandle:
        cached = self._cache.get(clip_uri)
        if cached is not None:
            self._cache.move_to_end(clip_uri)
            return cached
        handle = ClipHandle(clip_uri)
        self._cache[clip_uri] = handle
        while len(self._cache) > self._lru_size:
            _, evicted = self._cache.popitem(last=False)
            evicted.close()  # release the PyAV decoder buffers, see ClipHandle.close
        return handle
