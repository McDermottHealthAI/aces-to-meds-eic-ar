"""Reference inference runner: fill an aces-to-meds-eic-ar bundle using ``MEICAR_generate_trajectories``.

Requires a working `MEDS_EIC_AR <https://github.com/mmcdermott/MEDS_EIC_AR>`_ installation (pass its
CLI via ``--meicar-cmd``, e.g. ``/path/to/MEDS_EIC_AR/.venv/bin/MEICAR_generate_trajectories``) and a
trained model directory (``best_model.ckpt`` + ``config.yaml``). The script:

1. writes the bundle's index as a task-label directory (``<tmp>/<split>.parquet``);
2. invokes ``MEICAR_generate_trajectories`` for the requested number of trajectories;
3. moves the generated ``<split>/<i>.parquet`` files into the bundle's ``trajectories/``;
4. records ``inference_stats.json`` (GPU-seconds = wall time of the generation process x GPUs).

Usage:
  python meicar_run_bundle.py --bundle BUNDLE --model-dir MODEL_DIR --meicar-cmd CMD \
      --tensorized-cohort-dir COHORT [--splits held_out,...] [--n-samples N] [--max-new-tokens M] \
      [hydra overrides ...]
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import polars as pl


def gpu_count() -> int:
    """The number of visible CUDA devices (0 when nvidia-smi is unavailable)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return len([line for line in out.stdout.splitlines() if line.strip()])
    except Exception:
        return 0


def main() -> None:
    """Runs generation for a bundle and records its cost."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--meicar-cmd", required=True, help="path to MEICAR_generate_trajectories")
    ap.add_argument(
        "--tensorized-cohort-dir",
        required=True,
        help="the tensorized cohort the model was trained on (datamodule.config.tensorized_cohort_dir)",
    )
    ap.add_argument("--splits", default="held_out", help="comma list; rows are routed to their split")
    ap.add_argument(
        "--meds-data-dir",
        default=None,
        help="raw MEDS data root (data/<split>/*.parquet) used to route index rows to splits; "
        "required when more than one split is given",
    )
    ap.add_argument("--n-samples", type=int, default=None, help="override the bundle's n_samples")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="rolling-generation budget")
    args, extra = ap.parse_known_args()
    args.extra = [a for a in extra if a != "--"]  # unrecognized args pass through as hydra overrides

    bundle = Path(args.bundle)
    request_fp = bundle / "request.json"
    query = json.loads((request_fp if request_fp.is_file() else bundle / "query.json").read_text())
    index = pl.read_parquet(bundle / "index.parquet")
    n_samples = args.n_samples or query.get("n_samples", 16)
    horizon_days = query.get("horizon_days")
    if args.max_new_tokens is None:
        print(
            f"WARNING: the bundle's advisory generation horizon is {horizon_days} days but no "
            "--max-new-tokens budget was given; generation runs on the model's default budget, and "
            "trajectories shorter than the horizon bias TEMPORAL labels negative (they count zero "
            "occurrences rather than abstaining).",
            file=sys.stderr,
        )

    splits = [sp.strip() for sp in args.splits.split(",") if sp.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        labels_dir = Path(tmp) / "task_labels"
        labels_dir.mkdir()
        labels = index.select(
            "subject_id",
            "prediction_time",
            pl.lit(False).alias("boolean_value"),  # placeholder; generation only uses the time
        )
        if len(splits) == 1:
            labels.write_parquet(labels_dir / f"{splits[0]}.parquet")
        else:
            if not args.meds_data_dir:
                sys.exit("--meds-data-dir is required with multiple splits (to route rows to splits)")
            routed = 0
            for sp in splits:
                members = pl.concat(
                    [
                        pl.scan_parquet(f).select("subject_id").unique()
                        for f in sorted((Path(args.meds_data_dir) / "data" / sp).glob("*.parquet"))
                    ]
                ).collect()["subject_id"]
                part = labels.filter(pl.col("subject_id").is_in(members))
                part.write_parquet(labels_dir / f"{sp}.parquet")
                routed += part.height
            if routed != len(labels):
                sys.exit(
                    f"{len(labels) - routed} index row(s) belong to none of the splits {splits}; "
                    "generation would silently skip them. Add their splits or fix --meds-data-dir."
                )

        out_dir = Path(tmp) / "generated"
        split_list = ",".join(splits)
        # hydra flags (--config-name=...) must precede positional overrides
        flag_extras = [a for a in args.extra if a.startswith("-")]
        override_extras = [a for a in args.extra if not a.startswith("-")]
        cmd = [
            args.meicar_cmd,
            *flag_extras,
            f"model_initialization_dir={args.model_dir}",
            f"output_dir={out_dir}",
            f"datamodule.config.tensorized_cohort_dir={args.tensorized_cohort_dir}",
            f"datamodule.config.task_labels_dir={labels_dir}",
            f"inference.N_trajectories_per_task_sample={n_samples}",
            f"inference.generate_for_splits=[{split_list}]",
            "do_overwrite=True",
            *override_extras,
        ]
        if args.max_new_tokens:
            cmd.append(f"rolling_generation.max_new_tokens={args.max_new_tokens}")

        n_gpus = max(gpu_count(), 1)
        t0 = time.perf_counter()
        result = subprocess.run(cmd)
        wall = time.perf_counter() - t0
        if result.returncode != 0:
            sys.exit(result.returncode)

        traj_dir = bundle / "trajectories"
        if traj_dir.exists():
            shutil.rmtree(traj_dir)
        traj_dir.mkdir()
        moved = 0
        by_idx: dict[str, list[Path]] = {}
        for sp in splits:
            for fp in sorted((out_dir / sp).glob("*.parquet")):
                by_idx.setdefault(fp.name, []).append(fp)
        for name, fps in sorted(by_idx.items()):
            pl.concat([pl.read_parquet(f) for f in fps], how="vertical_relaxed").write_parquet(
                traj_dir / name
            )
            moved += 1

    stats = {
        "horizon_days": horizon_days,
        "max_new_tokens": args.max_new_tokens,
        "wall_seconds": wall,
        "n_gpus": n_gpus,
        "gpu_seconds": wall * n_gpus,
        "n_rows_scored": len(index),
        "n_trajectories": moved,
        "gpu_seconds_per_row": wall * n_gpus / max(len(index), 1),
        "gpu_seconds_per_trajectory_row": wall * n_gpus / max(len(index) * max(moved, 1), 1),
    }
    (bundle / "inference_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
