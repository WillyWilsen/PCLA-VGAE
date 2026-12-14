"""Train a new run with exactly the configuration stored in an existing checkpoint, changing only the seed.

Reads checkpoint["config"] (the train.py arguments of the source run) and calls train.py with the same
values, a new --seed and a new --run-name. Used to repeat seed-42 ablations on seeds 43 and 44.

Example
    python retrain_like.py --source experiments/abl_condition_noproperty_20ep_seed42/best.pt --seed 43 --epochs 20 --run-name abl_condition_noproperty_20ep_seed43
    python retrain_like.py --source ... --seed 43 --run-name ... --dry-run   # print the command only
"""

import argparse
import subprocess
import sys
import os

import torch

SKIP = {"model_type", "input_dim", "property_dim", "lattice_dim", "batch_size", "num_parameters",
        "init_from", "seed"}
RENAME = {"fusion_type": "fusion", "learning_rate": "lr", "selection_metric": "select_by"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="best.pt of the run to copy")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output-dir", default="experiments")
    ap.add_argument("--epochs", type=int, required=True, help="epochs of the source run (not stored in the checkpoint)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = torch.load(args.source, map_location="cpu", weights_only=False)["config"]
    if cfg.get("init_from"):
        sys.exit(f"{args.source} was fine-tuned from {cfg['init_from']}; repeat that run by hand")
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py"),
           "--run-name", args.run_name, "--seed", str(args.seed), "--output-dir", args.output_dir, "--epochs", str(args.epochs)]
    for k, v in cfg.items():
        if k in SKIP or v is None:
            continue
        if k == "degree_head":
            if not v:
                cmd.append("--no-degree-head")
            continue
        flag = "--" + RENAME.get(k, k).replace("_", "-")
        if isinstance(v, bool):
            if v:
                cmd.append(flag)
            continue
        cmd += [flag, str(v)]
    print(" ".join(cmd))
    if not args.dry_run:
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
