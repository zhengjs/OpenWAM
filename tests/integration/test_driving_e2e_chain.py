"""Full e2e-aligned driving chain (P2-P10) on a synthetic clip + a REAL Lance index.

Covers what the unit tests cannot: the shipped YAML configs resolve and build,
the 13-stage chain produces a complete ``PipelineContext`` (visual + ego state +
xy/yaw trajectory + the new alon/dyaw control channels + a back-filled prompt),
the RUNTIME trajectory is bit-compatible with the Lance-precomputed
``gt_future_traj_ego`` column, optional topics degrade without breaking the
prompt structure, and the stage-6 consistency gate holds on a physically
consistent clip (data-side rollout == GT xy).
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("lance", reason="driving extra (pylance) not installed")

from omegaconf import OmegaConf

from openwam.contracts.collate import collate_pipeline_contexts
from openwam.contracts.config_schema import (
    PreprocessorChainConfig,
    ProcessorSpec,
    validate_config_block,
)
from openwam.dataloader.dataset.driving.autodriving_dataset import AutoDrivingDataset
from openwam.dataloader.dataset.driving.dummy_dataset import DummyDrivingDataset
from openwam.dataloader.preprocessors import PreProcessorPipeline
from openwam.dataloader.preprocessors.constant import DatasetKey
from openwam.dataloader.preprocessors.navigation_text_processor import FALLBACK_NAV_TEXT
from openwam.dataloader.preprocessors.trajectory_processor import TrajectoryProcessor
from openwam.dataloader.utils.kinematics import integrate_state
from openwam.dataloader.utils.synthetic_clip import CAMERA_LAYOUT

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_NAME = "dummy_driving_v0"

CONFIGS = [
    "configs/dataloader/preprocessors/driving_default.yaml",
    "configs/dataloader/driving/dummy.yaml",
    "configs/dataloader/driving/dummy_vla.yaml",
]


def chain_from_yaml(rel_path: str, root: Path, stats: Path) -> PreprocessorChainConfig:
    """Load a shipped config and resolve its ``${dataloader.*}`` interpolations."""
    cfg = OmegaConf.load(REPO_ROOT / rel_path)
    parent = OmegaConf.create(
        {"dataloader": {"dataset_dir": str(root), "stats_path": str(stats)}}
    )
    resolved = OmegaConf.to_container(OmegaConf.merge(parent, cfg), resolve=True)
    # driving_default.yaml IS the chain block; the dataset configs nest it.
    block = resolved.get("preprocessor_chain") or {"chain": resolved["chain"]}
    return validate_config_block(block, PreprocessorChainConfig)


@pytest.fixture(scope="module")
def storage(tmp_path_factory):
    """Synthetic 30s clip + real Lance index, read through the shipped dummy.yaml."""
    root = tmp_path_factory.mktemp("driving_e2e_chain")
    stats = root / "dataset_statistics.json"
    chain = chain_from_yaml("configs/dataloader/driving/dummy.yaml", root, stats)
    ds = DummyDrivingDataset(
        dataset_dir=str(root), stats_path=str(stats), preprocessor_chain=chain,
        num_samples=4, name=DATASET_NAME, dataset_name=DATASET_NAME,
    )
    return {"root": root, "stats": stats, "ds": ds, "chain": chain}


def row_data(storage, idx: int = 0) -> dict:
    """The chain's initial dict for one Lance row (before any processor runs)."""
    ds = storage["ds"]
    return ds._row_to_data(ds._table.slice(idx, 1).to_pylist()[0])


# ------------------------------------------------------------- full chain ----


def test_chain_produces_complete_pipeline_context(storage):
    ctx = storage["ds"][0]

    # wam_canvas visual layout: 4-frame window (current + {-3,-6,-9}) at [96, 128].
    assert ctx.pixel_values is not None and ctx.pixel_values_by_cam is None
    assert tuple(ctx.pixel_values.shape) == (4, 3, 96, 128)

    # ego state through topic_sync + ego_state (speed + yaw_rate + rot6d = 8).
    assert tuple(ctx.ego_state_tensor.shape) == (3, 8)

    # xy / yaw block still normalized by the existing `trajectory` stats block.
    assert tuple(ctx.gt_trajectory_norm.shape) == (60, 3)
    assert bool(ctx.trajectory_mask.all())

    # e2e control channels: PHYSICAL units, never normalized.
    assert tuple(ctx.gt_future_alon.shape) == (60, 1)
    assert tuple(ctx.gt_future_dyaw.shape) == (60, 1)
    assert tuple(ctx.ego_current_state.shape) == (6,)
    assert torch.isfinite(ctx.gt_future_alon).all()
    assert float(ctx.ego_current_state[3]) > 0.0  # current speed from ego_motion


def test_prompt_is_fully_back_filled(storage):
    prompt = storage["ds"][0].prompt
    assert isinstance(prompt, str) and prompt
    # every placeholder P9 emitted was filled by P10
    for placeholder in ("<v_x>", "<v_y>", "<v2_navigation>", "<v2_stubs>",
                        "<clean_v2_path>", "<navi_img_str>", "<lane_change>"):
        assert placeholder not in prompt
    assert "V_x = " in prompt and "Navigation instructions" in prompt
    assert "<traj_start><traj_end>" in prompt  # model-side markers survive


def test_collate_stacks_the_new_control_channels(storage):
    batch = collate_pipeline_contexts([storage["ds"][0], storage["ds"][1]])
    assert tuple(batch.gt_future_alon.shape) == (2, 60, 1)
    assert tuple(batch.gt_future_dyaw.shape) == (2, 60, 1)
    assert tuple(batch.ego_current_state.shape) == (2, 6)
    assert tuple(batch.gt_trajectory_norm.shape) == (2, 60, 3)


# ------------------------------------------------- runtime vs Lance parity ----


def test_runtime_trajectory_matches_lance_precomputed_gt(storage):
    """The runtime P3 xy/yaw/valid channels must equal the Lance column that
    ingest precomputed — the dataset_statistics.json `trajectory` block and the
    existing ego_state normalization stay valid."""
    baseline_chain = PreprocessorChainConfig(chain=[
        ProcessorSpec(name="VideoDecodeProcessor", kwargs={"history_offsets": [-3, -6, -9]}),
        ProcessorSpec(name="TopicSyncProcessor", kwargs={"t_hist": 3, "stride_us": 50_000,
                                                 "rot6d_source": "yaw_quat"}),
        ProcessorSpec(name="MultiViewImageProcessor", kwargs={
            "mode": "wam_canvas",
            "camera_layout": ["cam_front", "cam_front_left", "cam_rear"],
            "canvas_size": [96, 128],
        }),
        ProcessorSpec(name="EgoStateProcessor", kwargs={"stats_path": str(storage["stats"])}),
    ])
    baseline = AutoDrivingDataset(
        lance_uri=str(storage["root"] / "lance_indices" / f"{DATASET_NAME}.lance"),
        stats_path=str(storage["stats"]),
        preprocessor_chain=baseline_chain,
        name=DATASET_NAME,
    )
    assert len(baseline) == len(storage["ds"]) == 4

    for idx in range(len(baseline)):
        runtime, lance = storage["ds"][idx], baseline[idx]
        assert torch.equal(runtime.gt_trajectory_norm, lance.gt_trajectory_norm), idx
        assert torch.equal(runtime.trajectory_mask, lance.trajectory_mask), idx
        # the runtime channels are present only on the new chain
        assert lance.gt_future_alon is None and runtime.gt_future_alon is not None


# ------------------------------------------------------ topic degradation ----


def _stripped_clip(storage, name: str = "clipA_no_nav") -> Path:
    """Same clip without ``topics/navigation.parquet`` (the P4 runtime source)."""
    src = Path(row_data(storage)[DatasetKey.CLIP_URI])
    dst = storage["root"] / "raw_clips" / name
    (dst / "topics").mkdir(parents=True)
    for mp4 in (src / "cams").glob("*.mp4"):
        (dst / "cams").mkdir(exist_ok=True)
        shutil.copy(mp4, dst / "cams" / mp4.name)
    shutil.copy(src / "calib.json", dst / "calib.json")
    for topic in ("ego_motion.parquet", "localization.parquet"):
        shutil.copy(src / "topics" / topic, dst / "topics" / topic)
    return dst


def test_missing_optional_topics_degrade_without_breaking_the_prompt(storage):
    """No navigation topic + no fsm_action column + no V2 msg + no OnlineLocalMap:
    constant shapes, e2e fallback sentence, no exception."""
    pipeline = PreProcessorPipeline.from_config(storage["chain"])
    data = row_data(storage)
    data[DatasetKey.CLIP_URI] = str(_stripped_clip(storage))
    data[DatasetKey.NAV_INSTRUCTION] = ""
    data[DatasetKey.COT_TEXT] = None
    data[DatasetKey.FSM_ACTION] = None  # the index does not carry the column
    data[DatasetKey.LANE_CHANGE_DIRECTION] = None

    out = pipeline.process(data)
    ctx = AutoDrivingDataset._assemble_context(out)

    assert FALLBACK_NAV_TEXT in ctx.prompt
    assert "V_x = " in ctx.prompt and "<traj_start><traj_end>" in ctx.prompt
    assert tuple(ctx.gt_future_alon.shape) == (60, 1)
    assert tuple(ctx.ego_current_state.shape) == (6,)
    assert out[DatasetKey.V2_NAVIGATION].shape == (20, 2)      # constant empty geometry
    assert bool(np.asarray(out[DatasetKey.V2_NAVIGATION_MASK]).all())
    assert out[DatasetKey.NAVI_IMAGE].shape == (1, 128, 256, 3)  # constant placeholder
    assert bool(np.asarray(out[DatasetKey.MASK_NAVIGATION]).any()) is False


# ----------------------------------------------------------- shipped configs ----


@pytest.mark.parametrize("rel_path", CONFIGS)
def test_shipped_configs_build_their_chain(storage, rel_path):
    chain = chain_from_yaml(rel_path, storage["root"], storage["stats"])
    pipeline = PreProcessorPipeline.from_config(chain)
    assert len(pipeline) == len(chain.chain) >= 12

    infer = PreProcessorPipeline.from_config(chain, training=False)
    infer_names = {type(p).__name__ for p in infer.preprocessors}
    # training-only read stages are dropped on the inference path
    assert not infer_names & {
        "VideoDecodeProcessor", "TopicSyncProcessor",
        "TrajectoryProcessor", "NavigationTextProcessor",
    }


def test_vla_config_runs_end_to_end(storage):
    """dummy_vla.yaml: standard_tensor with heterogeneous per-cam resolutions."""
    chain = chain_from_yaml("configs/dataloader/driving/dummy_vla.yaml",
                            storage["root"], storage["stats"])
    pipeline = PreProcessorPipeline.from_config(chain)
    ctx = AutoDrivingDataset._assemble_context(pipeline.process(row_data(storage)))

    assert set(ctx.pixel_values_by_cam) == set(CAMERA_LAYOUT)
    assert tuple(ctx.pixel_values_by_cam["cam_front"].shape) == (4, 3, 64, 128)
    assert tuple(ctx.pixel_values_by_cam["cam_rear"].shape) == (4, 3, 32, 64)
    assert tuple(ctx.gt_future_alon.shape) == (60, 1)
    assert "<v_x>" not in ctx.prompt


# -------------------------------------------- stage-6 rollout consistency ----


def _consistent_clip(root: Path, name: str = "clipC", n_loc: int = 120,
                     loc_hz: int = 10, speed: float = 8.0):
    """Topics-only clip whose ego_motion speed AGREES with the localization."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    clip = root / "raw_clips" / name
    (clip / "topics").mkdir(parents=True)
    t0 = 1_700_000_000_000_000_000
    ts = t0 + (1_000_000_000 // loc_hz) * np.arange(n_loc, dtype=np.int64)
    t_s = (ts - t0) / 1e9
    pq.write_table(
        pa.table({"timestamp_ns": ts, "x": speed * t_s,
                  "y": np.zeros(n_loc), "yaw": np.zeros(n_loc)}),
        clip / "topics" / "localization.parquet",
    )
    ego_ts = t0 + 1_000_000 * np.arange(n_loc * (1000 // loc_hz), dtype=np.int64)  # 1 kHz
    pq.write_table(
        pa.table({"timestamp_ns": ego_ts,
                  "speed": np.full(len(ego_ts), speed),
                  "yaw_rate": np.zeros(len(ego_ts))}),
        clip / "topics" / "ego_motion.parquet",
    )
    (clip / "calib.json").write_text(json.dumps({"cameras": {}}), encoding="utf-8")
    return clip, t0


def test_stage6_gate_holds_on_a_consistent_clip(storage):
    """``fde_check='drop'`` must NOT fire when the measured (a_lon, dyaw) really
    roll out to the GT xy — i.e. the data-side kinematics agree with the sample."""
    clip, t0 = _consistent_clip(storage["root"])
    proc = TrajectoryProcessor(
        future_len=60, past_len=1, dt_pred_us=100_000, fde_check="drop",
    )
    out = proc.process({
        DatasetKey.CLIP_URI: str(clip),
        DatasetKey.ANCHOR_TIMESTAMP_US: int(t0) // 1000 + 2_000_000,  # 2s in
    })

    future_xy = out[DatasetKey.FUTURE_TRAJECTORY]
    rolled = integrate_state(
        out[DatasetKey.FUTURE_TRAJECTORY_ALON].reshape(-1),
        out[DatasetKey.FUTURE_TRAJECTORY_DYAW].reshape(-1),
        out[DatasetKey.EGO_CURRENT_STATE],
        out[DatasetKey.TRAJECTORY_DT_S],
    )
    assert np.allclose(rolled[1:, :2], future_xy, atol=1e-3)
    assert np.allclose(future_xy[:, 0], 8.0 * 0.1 * np.arange(1, 61), atol=1e-3)
    assert np.allclose(out[DatasetKey.FUTURE_TRAJECTORY_ALON], 0.0, atol=1e-6)
