"""Full local evaluation of one trained PCLA-VGAE run, in order. Steps whose output
already exists are skipped (--force redoes them), so an interrupted run can simply
be started again.

    1 evaluate.py            threshold decoding, condition-shuffle tests
    2 select_decoder.py      decoder choice on validation (periodic, dangling-aware)
    3 validity.py            MetamatBench validity
    4 fe_selection.py        FE-based selection on the first --limit test graphs
    5 result_stats.py        bias, tolerance bands, paired tests
    6 export_predictions.py  structures in the common format for method comparison

Example
    python run_pipeline.py --checkpoint experiments/pcla_vgae_seed42/best.pt --workers 6
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="step numbers to run")
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="first N validation/test graphs for steps 1, 2, 3 and 6 (ablations)")
    args = ap.parse_args()

    ck, run = args.checkpoint, os.path.dirname(args.checkpoint)
    fe_dir = os.path.join(run, "fe_selection")

    lim = ["--limit", str(args.eval_limit)] if args.eval_limit else []

    def script(name):
        return [sys.executable, os.path.join(HERE, name)]

    steps = [
        (
            1,
            os.path.join(run, "evaluation", "test_results.json"),
            script("evaluate.py") + ["--checkpoint", ck] + lim,
        ),
        (
            2,
            os.path.join(run, "decoder", "results.json"),
            script("select_decoder.py") + ["--checkpoint", ck] + lim,
        ),
        (
            3,
            os.path.join(run, "validity", "validity.json"),
            script("validity.py") + ["--checkpoint", ck] + lim,
        ),
        (
            4,
            os.path.join(fe_dir, "sample_fe.json"),
            script("fe_selection.py")
            + [
                "--checkpoint",
                ck,
                "--limit",
                str(args.limit),
                "--workers",
                str(args.workers),
                "--output-dir",
                fe_dir,
            ],
        ),
        (
            5,
            os.path.join(run, "stats", "stats.json"),
            script("result_stats.py")
            + [
                "--runs",
                f"r={fe_dir}",
                "--pairs",
                "r:mix_best50,r:transfer_best50",
                "r:mix_best20,r:transfer_best20",
                "r:model_best50,r:transfer_best50",
                "--out-dir",
                os.path.join(run, "stats"),
            ],
        ),
        (
            6,
            os.path.join(run, "predictions", "pcla_vgae_gen.npz"),
            script("export_predictions.py") + ["--checkpoint", ck] + lim,
        ),
    ]
    t_all = time.time()
    deadline = os.environ.get("RUN_DEADLINE")
    for num, out, cmd in steps:
        if args.only and num not in args.only:
            continue
        if deadline and time.time() > float(deadline) and not os.path.exists(out):
            print(f"[{num}] deadline reached: run again to continue")
            sys.exit(3)
        if os.path.exists(out) and not args.force:
            print(f"[{num}] skip, exists: {out}")
            continue
        print(
            f"\n[{num}] {' '.join(os.path.basename(c) for c in cmd[1:2])} {' '.join(cmd[2:])}",
            flush=True,
        )
        t0 = time.time()
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[{num}] failed (exit {r.returncode}); later steps not run")
            sys.exit(r.returncode)
        print(f"[{num}] done in {(time.time() - t0) / 60:.1f} min")
    print(f"\nall steps finished in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
