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
      [--split held_out] [--n-samples N] [--max-new-tokens M] [--extra hydra.overrides ...]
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
    ap.add_argument("--split", default="held_out")
    ap.add_argument("--n-samples", type=int, default=None, help="override the bundle's n_samples")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="rolling-generation budget")
    ap.add_argument("--extra", nargs="*", default=[], help="extra hydra overrides")
    args = ap.parse_args()

    bundle = Path(args.bundle)
    request_fp = bundle / "request.json"
    query = json.loads((request_fp if request_fp.is_file() else bundle / "query.json").read_text())
    index = pl.read_parquet(bundle / "index.parquet")
    n_samples = args.n_samples or query.get("n_samples", 16)

    with tempfile.TemporaryDirectory() as tmp:
        labels_dir = Path(tmp) / "task_labels"
        labels_dir.mkdir()
        labels = index.select(
            "subject_id",
            "prediction_time",
            pl.lit(False).alias("boolean_value"),  # placeholder; generation only uses the time
        )
        labels.write_parquet(labels_dir / f"{args.split}.parquet")

        out_dir = Path(tmp) / "generated"
        cmd = [
            args.meicar_cmd,
            f"model_initialization_dir={args.model_dir}",
            f"output_dir={out_dir}",
            f"datamodule.config.task_labels_dir={labels_dir}",
            f"inference.N_trajectories_per_task_sample={n_samples}",
            f"inference.generate_for_splits=[{args.split}]",
            "do_overwrite=True",
            *args.extra,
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
        for fp in sorted((out_dir / args.split).glob("*.parquet")):
            shutil.move(str(fp), traj_dir / fp.name)
            moved += 1

    stats = {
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
