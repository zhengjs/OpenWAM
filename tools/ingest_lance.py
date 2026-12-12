"""Offline Track B ingestion CLI: raw_clips/ -> <name>.lance + dataset_statistics.json
(spec_data_zh.md §4 / §2).

Thin argparse shell over :func:`openwam.dataloader.utils.ingest.build_driving_index`
—the reusable core shared with the synthetic ``DummyDrivingDataset``. ``lance``
is only required for the final write; ``--dry-run`` runs the anchor matching,
ego-frame GT projection, instruction folding, and statistics emission and
prints the result, so the geometry/sync logic is verifiable on hosts without
lance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from openwam.dataloader.utils.ingest import build_driving_index  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--storage-root", required=True, help="dir containing raw_clips/")
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--cams", required=True, help="comma-separated camera names (first = ref)")
    p.add_argument("--anchor-start-us", type=int, default=0, help="offset of the first anchor from clip start")
    p.add_argument("--anchor-stride-us", type=int, default=500_000)
    p.add_argument("--t-pred", type=int, default=40)
    p.add_argument("--t-hist", type=int, default=1)
    p.add_argument("--dt-pred-us", type=int, default=100_000, help="future trajectory stride")
    p.add_argument("--frame-tol-us", type=int, default=10_000)
    p.add_argument("--rot6d-source", default=None, help="ego_motion quat column → rot6d")
    p.add_argument("--scene-tags", default="", help="comma-separated tags stamped on every row")
    p.add_argument("--stats-mode", default="q99", choices=["q99", "min_max", "mean_std"])
    p.add_argument("--dry-run", action="store_true", help="compute + print stats, skip lance write")
    args = p.parse_args()

    cams = [c for c in args.cams.split(",") if c]
    tags = [t for t in args.scene_tags.split(",") if t]

    result = build_driving_index(
        args.storage_root,
        args.dataset_name,
        cams,
        anchor_start_us=args.anchor_start_us,
        anchor_stride_us=args.anchor_stride_us,
        t_pred=args.t_pred,
        t_hist=args.t_hist,
        dt_pred_us=args.dt_pred_us,
        frame_tol_us=args.frame_tol_us,
        rot6d_source=args.rot6d_source,
        scene_tags=tags,
        stats_mode=args.stats_mode,
        write_lance=not args.dry_run,
    )

    stats = result["stats"]
    print(f"[stats] {result['stats_path']}: D_state={stats['D_state']} D_action={stats['D_action']} "
          f"T_hist={stats['T_hist']} T_pred={stats['T_pred']}")
    n = len(result["rows"])
    if args.dry_run:
        print(f"[dry-run] {n} samples; skipping lance write")
    else:
        print(f"[lance] {result['lance_uri']}: {n} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
