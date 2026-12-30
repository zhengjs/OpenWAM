"""Render training-sample visuals (cameras + BEV + prompt + a_lon/dyaw curves) for a run.

    # model predictions from a run directory (latest checkpoint) over the train split
    python scripts/tools/visualize_alondyaw_batch.py --run-dir outputs/openwam_checkpoints/vla_physicalai_alondyaw/<run> \
        --split train --num-samples 6

    # ground truth only (no model): data sanity check
    python scripts/tools/visualize_alondyaw_batch.py --split test --num-samples 4 --out-dir outputs/vis_data

Images go to ``<out-dir>/visuals/step_<n>.png`` plus ``index.html`` (arrow-key slider).
``--batch-size 1`` keeps one image per sample; with a larger batch only sample 0 of
each batch is rendered unless ``--all-samples`` is given (then every sample of the
batch is drawn using the head's ``last_prediction``).
"""

from __future__ import annotations

import argparse
import functools
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

SPLITS = {"train": "alpamayo_aligned:train", "test": "alpamayo_aligned:test"}


def _compose_cfg(scene_tag: str):
    from hydra import compose, initialize_config_dir

    overrides = [
        "+experiment=vla_physicalai_alondyaw",
        "dataloader=driving/physicalai_av_dense_base",
        f"dataloader.scene_tags=[{scene_tag}]",
    ]
    with initialize_config_dir(config_dir=os.path.join(PROJECT_ROOT, "configs"), version_base=None):
        return compose("train.yaml", overrides=overrides)


def _latest_run_dir(base: str) -> str:
    import glob

    if os.path.isfile(os.path.join(base, "config.yaml")):
        return base
    runs = sorted(d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d))
    if not runs:
        raise FileNotFoundError(f"no run directory under {base}")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default=None, help="training run dir with checkpoint_step_*.safetensors (omit for GT-only rendering)")
    parser.add_argument("--split", default="train", choices=list(SPLITS))
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--all-samples", action="store_true", help="render every sample of each batch, not just sample 0")
    parser.add_argument("--out-dir", default=None, help="where to write visuals/ (default: the run dir, else outputs/vis_<split>)")
    args = parser.parse_args()

    from openwam.dataloader.dataset.registry import build_dataset
    from openwam.dataloader.utils.robot_data_adapter import collate_training_batch
    from openwam.utils.driving_visualizer import render_training_sample

    out_dir = args.out_dir or (args.run_dir and _latest_run_dir(args.run_dir)) or os.path.join("outputs", f"vis_{args.split}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _compose_cfg(SPLITS[args.split])
    arch = None
    if args.run_dir:
        from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir

        run_dir = _latest_run_dir(args.run_dir)
        _, arch, ckpt_cfg = build_architecture_from_ckpt_dir(run_dir, weights_required=True, override_cfg=cfg)
        arch.freeze_modules(list(ckpt_cfg.model.get("freeze", [])))
        arch.set_dtype_device(torch.bfloat16 if device.type == "cuda" else torch.float32, device)
        arch.eval()

    dataset = build_dataset(cfg.dataloader, split="train")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=functools.partial(collate_training_batch, padding_side=str(cfg.training.padding_side)),
    )
    n = 0
    with torch.no_grad():
        for batch in loader:
            if arch is not None:
                inputs = arch.prepare_inputs(batch)
                arch.compute_loss(**inputs, lambda_video=0.0, lambda_action=1.0)
            indices = range(batch.ego_current_state.shape[0]) if args.all_samples else (0,)
            for b in indices:
                image = render_training_sample(batch, architecture=arch, sample_index=b, step=n, output_path=out_dir)
                if image is not None:
                    n += 1
                    print(f"[{n}/{args.num_samples}] wrote {os.path.join(out_dir, 'visuals', f'step_{n - 1:06d}.png')}", flush=True)
                if n >= args.num_samples:
                    print(f"gallery: {os.path.join(out_dir, 'visuals', 'index.html')}")
                    return
    print(f"gallery: {os.path.join(out_dir, 'visuals', 'index.html')}")


if __name__ == "__main__":
    main()
