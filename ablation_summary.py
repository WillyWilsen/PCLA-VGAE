"""Ablation table from trained runs (no dataset, no GPU).

Each run needs <run>/summary.json, <run>/decoder/results.json (select_decoder.py)
and <run>/evaluation/test_results.json (evaluate.py). Reported on the test graphs
used by those scripts, with each run's own validation-selected decoder:
    rec F1 / AP          reconstruction (posterior)
    gen F1, P, R, AP     generation (prior mean)
    strut ratio, cons, connected
    shuffle drop         gen F1 with the graph's own target minus gen F1 with the
                         properties of another graph (prior_shufprop), and with the
                         whole condition swapped (prior_shuffle)
The decoding ablation (periodic tying, budget, dangle/repair) needs no training:
it is read from the decoder results of the run given with --decoding-from.

Example
    python ablation_summary.py --runs "Full=experiments/abl_full_seed42" "No property=experiments/abl_noprop_seed42" --decoding-from experiments/abl_full_seed42 --out experiments/results/ablation/summary
"""

import argparse
import json
import os

DECODING_ROWS = [
    ("raw / threshold", "no periodic decoding (threshold only)"),
    ("tie_mean / threshold", "+ tie + closure"),
    ("tie_mean / budget+repair", "+ budget + repair"),
    ("tie_mean / budget+dangle+repair", "+ dangle (full)"),
]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_row(run):
    dec = load(os.path.join(run, "decoder", "results.json"))
    ev = load(os.path.join(run, "evaluation", "test_results.json"))["test"]
    summ = load(os.path.join(run, "summary.json"))
    sel = dec["selected"]
    key = lambda mode: f"{sel[mode]['variant']} / {sel[mode]['decoder']}"  # noqa: E731
    rec = dec["test"]["posterior"][key("posterior")]
    gen = dec["test"]["prior_mean"][key("prior_mean")]
    cfg = summ["config"]
    return {
        "best_epoch": summ["best_epoch"],
        "parameters": cfg.get("num_parameters"),
        "condition": cfg.get("condition", "both"),
        "prior": cfg.get("prior", "learned"),
        "degree_head": cfg.get("degree_head", True),
        "node_features": cfg.get("node_features", "xyz_boundary"),
        "rec_f1": rec["f1"],
        "rec_ap": rec["ap"],
        "gen_f1": gen["f1"],
        "gen_precision": gen["precision"],
        "gen_recall": gen["recall"],
        "gen_ap": gen["ap"],
        "gen_auc": gen["auc"],
        "gen_strut_ratio": gen["edge_ratio"],
        "gen_cons": gen["cons"],
        "gen_connected": gen["connected"],
        "drop_shuffle_properties": ev["prior_mean"]["f1"] - ev["prior_shufprop"]["f1"],
        "drop_shuffle_condition": ev["prior_mean"]["f1"] - ev["prior_shuffle"]["f1"],
        "decoder_gen": key("prior_mean"),
    }


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="label=run_dir")
    ap.add_argument("--decoding-from", default=None, help="run whose decoder results give the decoding ablation")
    ap.add_argument("--out", default="experiments/results/ablation/summary")
    args = ap.parse_args()

    res, rows = {"models": {}, "decoding": {}}, []
    for item in args.runs:
        label, run = item.rsplit("=", 1) if "=" in item else (os.path.basename(item), item)
        if not os.path.exists(os.path.join(run, "decoder", "results.json")):
            print(f"skip {label}: {run}/decoder/results.json missing")
            continue
        r = run_row(run)
        res["models"][label] = r
        rows.append([label, str(r["best_epoch"]), f"{r['rec_f1']:.3f}", f"{r['rec_ap']:.3f}", f"{r['gen_f1']:.3f}",
                     f"{r['gen_precision']:.3f}", f"{r['gen_recall']:.3f}", f"{r['gen_ap']:.3f}",
                     f"{r['gen_strut_ratio']:.2f}", f"{r['gen_cons']:.3f}", f"{r['gen_connected']:.3f}",
                     f"{r['drop_shuffle_properties']:+.3f}", f"{r['drop_shuffle_condition']:+.3f}"])
    md = ["## Model ablation (test, validation-selected decoder)", "",
          md_table(["Variant", "epoch", "rec F1", "rec AP", "gen F1", "gen P", "gen R", "gen AP", "strut ratio",
                    "cons", "connected", "drop shuf. prop.", "drop shuf. cond."], rows)]

    if args.decoding_from:
        dec = load(os.path.join(args.decoding_from, "decoder", "results.json"))["test"]
        drows = []
        for key, label in DECODING_ROWS:
            row = []
            for mode in ("posterior", "prior_mean"):
                m = dec[mode].get(key)
                res["decoding"].setdefault(label, {})[mode] = m
                row += [f"{m['f1']:.3f}", f"{m['cons']:.3f}", f"{m['connected']:.3f}"] if m else ["-"] * 3
            drows.append([label] + row)
        md += ["", "## Decoding ablation (same trained model)", "",
               md_table(["Decoding", "rec F1", "rec cons", "rec connected", "gen F1", "gen cons", "gen connected"], drows)]

    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "ablation.json"), "w"), indent=2)
    with open(os.path.join(args.out, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved {args.out}/ablation.md and ablation.json")


if __name__ == "__main__":
    main()
