"""Mean +- standard deviation over seeds of the headline numbers (every run folder
must have gone through run_pipeline.py).

Example
    python seeds_summary.py --runs experiments/pcla_vgae_seed42 experiments/pcla_vgae_seed43 experiments/pcla_vgae_seed44 --out experiments/seeds_summary.json
"""

import argparse
import json
import os

import numpy as np

FE_METHODS = ("model_best1", "model_best50", "mix_best50", "transfer_best50", "model_hyb200")
STAT_METHODS = ("model_best1", "mix_best50", "transfer_best50")


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def collect(run):
    out = {}
    dec = load(os.path.join(run, "decoder", "results.json"))
    for mode, short in (("posterior", "rec"), ("prior_mean", "gen")):
        s = dec["selected"][mode]
        out[f"F1 {short}"] = dec["test"][mode][f"{s['variant']} / {s['decoder']}"]["f1"]
    ev = load(os.path.join(run, "evaluation", "test_results.json"))["test"]
    if "prior_shufprop" in ev:
        out["F1 drop gen, properties shuffled"] = (
            ev["prior_mean"]["f1"] - ev["prior_shufprop"]["f1"]
        )
    va = load(os.path.join(run, "validity", "validity.json"))["methods"]
    if "model:gen_periodic" in va:
        out["DR_p gen"] = va["model:gen_periodic"]["DR_p"]
        out["Conn_p gen"] = va["model:gen_periodic"]["Conn_p"]
    sf = load(os.path.join(run, "fe_selection", "sample_fe.json"))["results"]
    for m in FE_METHODS:
        if m in sf:
            out[f"median E error x, {m}"] = 10 ** sf[m]["median_logerr_E"]
            out[f"R2(E,G), {m}"] = sf[m]["R2_vs_FEgt"]["mean_EG"]
    st = load(os.path.join(run, "stats", "stats.json"))
    for m in STAT_METHODS:
        r = st["methods"].get(f"r:{m}")
        if r:
            out[f"E within 20%, {m}"] = r["E_within20"]
            out[f"bias E x, {m}"] = r["bias_E_factor"]
    t = st["paired"].get("r:mix_best50,r:transfer_best50")
    if t:
        out["mix50 - transfer50 (log10)"] = t["median_diff"]
        out["p, mix50 vs transfer50"] = t["wilcoxon_p"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="seeds_summary.json")
    args = ap.parse_args()
    rows = {r: collect(r) for r in args.runs}
    keys = list(next(iter(rows.values())))
    print(
        f"{'metric':<40}"
        + "".join(f"{os.path.basename(r)[-8:]:>12}" for r in rows)
        + f"{'mean':>10}{'std':>9}"
    )
    summary = {}
    for k in keys:
        vals = np.array([rows[r].get(k, np.nan) for r in rows], float)
        n_ok = int(np.sum(~np.isnan(vals)))
        summary[k] = {
            "values": vals.tolist(),
            "mean": float(np.nanmean(vals)),
            "std": float(np.nanstd(vals, ddof=1)) if n_ok > 1 else 0.0,
        }

        def fmt(x):
            return f"{x:.1e}" if k.startswith("p,") else f"{x:.3f}"

        print(
            f"{k:<40}"
            + "".join(f"{fmt(v):>12}" for v in vals)
            + f"{fmt(summary[k]['mean']):>10}{fmt(summary[k]['std']):>9}"
        )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"runs": args.runs, "summary": summary}, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
