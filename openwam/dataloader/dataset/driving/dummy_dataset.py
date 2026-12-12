"""Dummy autonomous-driving dataset (Track B debug): a synthetic clip + a REAL
Lance index, read through the identical production path.

``DummyDrivingDataset`` is a thin :class:`~openwam.dataloader.dataset.driving.autodriving_dataset.AutoDrivingDataset`
subclass. The ONLY synthetic part is the data: on first use it builds a
deterministic 30s @ 10 Hz, 7-camera surround clip
(``utils/synthetic_clip.build_synthetic_clip``) and ingests it through the SAME
reusable core as production (``utils/ingest.build_driving_index``) to produce a
real ``lance_indices/<dataset_name>.lance`` + ``dataset_statistics.json`` (4
keyframe rows per clip at t=3/10/17/24s). Everything downstream — the Lance
read, ``scene_tags`` filter, gt-width validation, ``_row_to_data``, the
preprocessor chain, ``_assemble_context``, collate — is inherited verbatim from
``AutoDrivingDataset``, so debugging the dummy exercises the real pipeline. Use
via registry type ``dummy_clip``.

Requires the ``driving`` extra (``pylance``): the index is a genuine Lance
dataset, not an in-memory stub.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

from openwam.contracts.config_schema import PreprocessorChainConfig
from openwam.dataloader.dataset.driving.autodriving_dataset import AutoDrivingDataset

logger = logging.getLogger(__name__)

__all__ = ["DummyDrivingDataset"]

# Synthetic-clip + ingest knobs (spec: 30s @ 10 Hz clip; keyframes at 3/10/17/24s
# -> exactly 4 rows per clip; 6s @ 10 Hz future trajectory -> T_pred 60, gt width
# 180). ``t_hist=1`` samples the ego stats AT the anchor (the anchor stride here
# is 7s, so a larger t_hist would look back past the clip start and under-cover
# the state range); T_hist in the stats is metadata only.
_N_FRAMES = 300
_FPS = 10
_ANCHOR_START_US = 3_000_000
_ANCHOR_STRIDE_US = 7_000_000
_T_PRED = 60
_DT_PRED_US = 100_000
_T_HIST = 1
_ROT6D_SOURCE = "yaw_quat"  # speed + yaw_rate + rot6d(6) = D_state 8
_STATS_MODE = "q99"


class DummyDrivingDataset(AutoDrivingDataset):
    """``AutoDrivingDataset`` over a self-generated synthetic clip + real index.

    Args:
        dataset_dir:        storage root; bootstraps ``raw_clips/clipA``,
                            ``lance_indices/<dataset_name>.lance`` and
                            ``dataset_statistics.json`` when missing (or ``force``).
        stats_path:         ``dataset_statistics.json`` — must be
                            ``<dataset_dir>/dataset_statistics.json`` (where ingest writes it).
        preprocessor_chain: chain config run per sample in ``__getitem__``.
        num_samples:        optional upper bound — keeps the FIRST N index rows
                            (the clip yields exactly 4; a larger N is clamped).
        scene_tags:         keep rows whose ``scene_tags`` contain ANY of these
                            (also stamped on the generated rows).
        name:               ``source_name`` stamped on every sample.
        dataset_name:       index name → ``lance_indices/<dataset_name>.lance``.
        cams:               cameras to index (default: ``CAMERA_LAYOUT``).
        force:              rebuild the clip + index even when present.
    """

    def __init__(
        self,
        dataset_dir: str,
        stats_path: str,
        preprocessor_chain: Optional[PreprocessorChainConfig] = None,
        num_samples: int = 4,
        scene_tags: Optional[Sequence[str]] = None,
        name: str = "dummy_clip",
        dataset_name: str = "dummy_clip",
        *,
        cams: Optional[Sequence[str]] = None,
        force: bool = False,
        anchor_start_us: int = _ANCHOR_START_US,
        anchor_stride_us: int = _ANCHOR_STRIDE_US,
        t_pred: int = _T_PRED,
        dt_pred_us: int = _DT_PRED_US,
        t_hist: int = _T_HIST,
        rot6d_source: Optional[str] = _ROT6D_SOURCE,
        stats_mode: str = _STATS_MODE,
    ):
        from openwam.dataloader.utils.ingest import build_driving_index
        from openwam.dataloader.utils.synthetic_clip import CAMERA_LAYOUT, build_synthetic_clip

        root = Path(dataset_dir)
        cam_list = list(cams) if cams else list(CAMERA_LAYOUT)
        lance_uri = str(root / "lance_indices" / f"{dataset_name}.lance")

        if force and (root / "raw_clips").is_dir():
            import shutil

            shutil.rmtree(root / "raw_clips")
        if not (root / "raw_clips").is_dir():
            logger.info("[dummy_clip] generating synthetic storage at %s", root)
            build_synthetic_clip(root, n_frames=_N_FRAMES, fps=_FPS)

        if force or not Path(lance_uri).exists():
            logger.info("[dummy_clip] ingesting real Lance index at %s", lance_uri)
            build_driving_index(
                root,
                dataset_name,
                cam_list,
                anchor_start_us=anchor_start_us,
                anchor_stride_us=anchor_stride_us,
                t_pred=t_pred,
                t_hist=t_hist,
                dt_pred_us=dt_pred_us,
                rot6d_source=rot6d_source,
                scene_tags=scene_tags,
                stats_mode=stats_mode,
                write_lance=True,
            )

        # Inherit the ENTIRE production read path (Lance read, scene_tags filter,
        # gt-width validation, _row_to_data, chain, _assemble_context).
        super().__init__(
            lance_uri=lance_uri,
            stats_path=stats_path,
            preprocessor_chain=preprocessor_chain,
            scene_tags=scene_tags,
            name=name,
        )
        # num_samples is an optional upper bound over the real index rows.
        if num_samples is not None and int(num_samples) >= 0:
            self._table = self._table.slice(0, int(num_samples))

    @classmethod
    def from_config(cls, config, split: str = "train") -> "DummyDrivingDataset":
        from openwam.dataloader.utils import get_cfg

        chain_cfg = None
        if get_cfg(config, "preprocessor_chain", None) is not None:
            chain_cfg = PreprocessorChainConfig(**dict(get_cfg(config, "preprocessor_chain")))
        dataset_name = get_cfg(config, "dataset_name", "dummy_clip")
        return cls(
            dataset_dir=get_cfg(config, "dataset_dir"),
            stats_path=get_cfg(config, "stats_path"),
            preprocessor_chain=chain_cfg,
            num_samples=int(get_cfg(config, "num_samples", 4)),
            scene_tags=get_cfg(config, "scene_tags", None),
            name=dataset_name,
            dataset_name=dataset_name,
            cams=get_cfg(config, "cams", None),
            force=bool(get_cfg(config, "force", False)),
            anchor_start_us=int(get_cfg(config, "anchor_start_us", _ANCHOR_START_US)),
            anchor_stride_us=int(get_cfg(config, "anchor_stride_us", _ANCHOR_STRIDE_US)),
            t_pred=int(get_cfg(config, "t_pred", _T_PRED)),
            dt_pred_us=int(get_cfg(config, "dt_pred_us", _DT_PRED_US)),
            t_hist=int(get_cfg(config, "t_hist", _T_HIST)),
            rot6d_source=get_cfg(config, "rot6d_source", _ROT6D_SOURCE),
            stats_mode=get_cfg(config, "stats_mode", _STATS_MODE),
        )
