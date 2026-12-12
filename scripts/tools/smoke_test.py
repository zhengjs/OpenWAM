"""Track B smoke test: chain the FULL training flow on synthetic dummy data.

    python scripts/tools/smoke_test.py                # storage + data check + 2 training steps
    python scripts/tools/smoke_test.py --no-train     # data layer only (no GPU/weights needed)
    python scripts/tools/smoke_test.py --experiment vla_driving_smoke --direct --steps 3

Stages:
  1. storage  — generate the synthetic 30s @ 10 Hz clip under
                outputs/dummy_driving_storage (skipped when present, --force
                rebuilds). The real Lance index + dataset_statistics.json are
                ingested on first dataset access in stage 2;
  2. data     — build the dataset from the dummy_clip config through the real
                registry + preprocessor chain, pull one sample, print the
                PipelineContext shapes the model bridge will consume;
  3. train    — subprocess `bash scripts/train.sh +experiment=wam_driving_smoke`
                (reuses the real entry point verbatim). REQUIRES the host to
                resolve the Wan2.2-TI2V-5B checkpoint (model_path in
                configs/model/video_backbone/wan22_ti2v_5b.yaml) and, in
                practice, a GPU — on a CPU-only box stop at --no-train.

Exit code 0 = all requested stages passed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_STORAGE = PROJECT_ROOT / "outputs" / "dummy_driving_storage"


def ensure_storage(root: Path, force: bool) -> None:
    """Stage 1: synthetic clip under ``root`` (idempotent).

    The Lance index + ``dataset_statistics.json`` are ingested on first dataset
    access (stage 2) by ``DummyDrivingDataset`` through the real ingest core;
    ``--force`` wipes the whole root so the clip, index and stats all regenerate.
    """
    from openwam.dataloader.utils.synthetic_clip import build_synthetic_clip

    if force and root.exists():
        import shutil

        shutil.rmtree(root)
    if (root / "raw_clips").is_dir():
        print(f"[smoke 1/3] storage exists: {root}")
        return
    print(f"[smoke 1/3] generating synthetic clip at {root}")
    build_synthetic_clip(root, n_frames=300, fps=10)
    print("[smoke 1/3] clip generated (lance index + stats build on first dataset access)")


def check_data_layer(configs_dir: Path, experiment: str) -> None:
    """Stage 2: registry -> dataset -> preprocessor chain -> one sample."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(configs_dir), version_base=None):
        cfg = compose(config_name="train", overrides=[f"+experiment={experiment}"])

    from openwam.dataloader.dataset.registry import build_dataset

    dataset = build_dataset(cfg.dataloader, split="train")
    print(f"[smoke 2/3] dataset: {type(dataset).__name__}, len={len(dataset)}, action_dim={dataset.action_dim}")

    ctx = dataset[0]
    pix_by_cam = getattr(ctx, "pixel_values_by_cam", None)
    fields = {
        "pixel_values": getattr(ctx, "pixel_values", None),
        "pixel_values_by_cam": {k: tuple(v.shape) for k, v in pix_by_cam.items()} if pix_by_cam else None,
        "ego_state_tensor": ctx.ego_state_tensor,
        "gt_trajectory_norm": ctx.gt_trajectory_norm,
        "trajectory_mask": ctx.trajectory_mask,
        "prompt": ctx.prompt,
    }
    print("[smoke 2/3] sample slots:")
    for name, value in fields.items():
        shape = tuple(value.shape) if hasattr(value, "shape") else value
        print(f"    {name}: {shape}")

    from openwam.dataloader.utils.robot_data_adapter import collate_training_batch

    batch = collate_training_batch([dataset[0], dataset[1]])
    pix_desc = tuple(batch.pixel_values.shape) if batch.pixel_values is not None else None
    cam_desc = (
        {k: tuple(v.shape) for k, v in batch.pixel_values_by_cam.items()}
        if getattr(batch, "pixel_values_by_cam", None)
        else None
    )
    print(
        f"[smoke 2/3] collated: pixel_values={pix_desc}, pixel_values_by_cam={cam_desc}, "
        f"actions={tuple(batch.gt_trajectory_norm.shape)}, prompt={batch.prompt}"
    )


def run_training(experiment: str, steps: int, *, direct: bool = False) -> int:
    """Stage 3: launch the real training entry on the chosen smoke experiment."""
    overrides = [
        f"+experiment={experiment}",
        f"training.max_steps={steps}",
        "training.debug=true",
    ]
    if direct:
        cmd = [sys.executable, "scripts/train.py", *overrides]
    else:
        cmd = ["bash", "scripts/train.sh", *overrides]
    print(f"[smoke 3/3] launching: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="wam_driving_smoke", help="Hydra +experiment=<name> config")
    parser.add_argument("--storage-root", type=Path, default=DEFAULT_STORAGE)
    parser.add_argument("--steps", type=int, default=2, help="training.max_steps for stage 3")
    parser.add_argument("--direct", action="store_true", help="run single-process `python scripts/train.py` (no torchrun)")
    parser.add_argument("--no-train", action="store_true", help="stop after the data-layer check (CPU-only hosts)")
    parser.add_argument("--force", action="store_true", help="regenerate the synthetic storage")
    args = parser.parse_args()

    ensure_storage(args.storage_root, args.force)
    check_data_layer(PROJECT_ROOT / "configs", args.experiment)

    if args.no_train:
        print("[smoke] --no-train: data layer OK, training skipped")
        return
    sys.exit(run_training(args.experiment, args.steps, direct=args.direct))


if __name__ == "__main__":
    main()
