"""Topology leakage check: results on test graphs whose topology does / does not occur in training.

A test graph is "seen" when its periodic quotient graph has the same Weisfeiler-Lehman hash
(novelty.topo_hash, geometry ignored) as some training graph of the same split, otherwise
"unseen". For each subset the script reports
    - generation F1 (mean per graph) from prediction files, on the whole test split
    - beam-FE results of the FE-selection runs (first --limit test graphs, as in fe_selection):
      Error E factor (10^median log error), R2 (E,G) and E within 20%

No model is run; only saved predictions and sample_fe_properties.npz are read.

Example (PowerShell)
    python leakage.py --seeds 42 43 44 `
      --predictions "PCLA-VGAE=experiments/pcla_vgae_seed{s}/predictions/pcla_vgae_gen.npz" `
                    "Edge diffusion=experiments/ediff50_seed{s}/predictions/edge_diffusion_gen_periodic_k1.npz" `
      --fe "PCLA-VGAE=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz" `
           "Edge diffusion=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz" `
      --out experiments/results/leakage
"""

import argparse
import json
import os

import numpy as np

from data import load_metamaterial_dataset, split_dataset
from fe_metrics import prop_errors, r2_table
from novelty import topo_hash, upper
from predictions import load_predictions

FE_METHODS = ["model_best1", "model_best50", "model_hyb200", "transfer_best50", "mix_best50", "retrieval_free"]
LOG20 = np.log10(1.2)


def edge_set(pairs):
    p = np.asarray(pairs).reshape(-1, 2)
    return {(int(min(a, b)), int(max(a, b))) for a, b in p if a != b}


def f1(pred, truth):
    if not pred and not truth:
        return 1.0
    tp = len(pred & truth)
    return 2 * tp / max(len(pred) + len(truth), 1)


def fe_summary(P, gt, idx):
    if len(idx) == 0:
        return {"graphs": 0}
    e = np.array([prop_errors(P[i], gt[i])["logerr_E"] for i in idx])
    # E within 20%: share of the three Young's moduli
    pm, rm = np.maximum(P[idx, :3], 1e-12), np.maximum(gt[idx, :3], 1e-12)
    w20 = float(np.mean(np.abs(np.log10(pm / rm)) <= LOG20))
    r2 = r2_table(P[idx], gt[idx])["mean_EG"] if len(idx) > 2 else float("nan")
    return {"graphs": int(len(idx)), "error_E": float(10 ** np.median(e)), "R2_EG": float(r2), "E_within20": w20}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--predictions", nargs="*", default=[], help="NAME=path with {s} for the seed")
    ap.add_argument("--fe", nargs="*", default=[], help="NAME=sample_fe_properties.npz with {s}")
    ap.add_argument("--out", default="experiments/results/leakage")
    args = ap.parse_args()

    data = load_metamaterial_dataset()
    rows = {}  # (kind, name, method, subset) -> list over seeds
    counts = []
    pooled_e = {}  # FE pooled over seeds: (name, method, subset) -> (P list, gt list)
    for s in args.seeds:
        train, _, test = split_dataset(data, seed=s)
        train_set = {topo_hash(d.frac_coords.numpy(), upper(d.edge_index.numpy())) for d in train}
        seen = np.array([topo_hash(d.frac_coords.numpy(), upper(d.edge_index.numpy())) in train_set for d in test])
        counts.append({"seed": s, "test": int(len(test)), "seen": float(seen.mean())})
        print(f"seed {s}: {len(test)} test graphs, topology seen in training: {seen.mean():.3f}")

        for spec in args.predictions:
            name, path = spec.split("=", 1)
            preds = load_predictions(path.format(s=s))[0]
            for subset, mask in (("all", np.ones_like(seen)), ("seen", seen), ("unseen", ~seen)):
                vals = [f1(edge_set(preds[i][1]), edge_set(upper(test[i].edge_index.numpy())))
                        for i in preds if i < len(test) and mask[i]]
                rows.setdefault(("f1", name, "generation", subset), []).append(float(np.mean(vals)) if vals else np.nan)

        for spec in args.fe:
            name, path = spec.split("=", 1)
            z = np.load(path.format(s=s))
            gt = z["gt"]
            n = len(gt)
            for m in FE_METHODS:
                if m not in z.files:
                    continue
                P = z[m]
                for subset, mask in (("all", np.ones(n, bool)), ("seen", seen[:n]), ("unseen", ~seen[:n])):
                    idx = np.where(mask)[0]
                    rows.setdefault(("fe", name, m, subset), []).append(fe_summary(P, gt, idx))
                    acc = pooled_e.setdefault((name, m, subset), ([], []))
                    acc[0].append(P[idx]); acc[1].append(gt[idx])

    out = {"counts": counts, "f1": {}, "fe_pooled": {}}
    lines = ["Topology seen in training (WL hash of the periodic quotient graph):", ""]
    lines += [f"- seed {c['seed']}: {c['seen']:.1%} of {c['test']} test graphs" for c in counts]
    if any(k[0] == "f1" for k in rows):
        lines += ["", "| Generator | F1 all | F1 seen | F1 unseen |", "|---|---|---|---|"]
        for name in dict.fromkeys(k[1] for k in rows if k[0] == "f1"):
            v = {sub: np.nanmean(rows[("f1", name, "generation", sub)]) for sub in ("all", "seen", "unseen")}
            out["f1"][name] = v
            lines.append(f"| {name} | {v['all']:.3f} | {v['seen']:.3f} | {v['unseen']:.3f} |")
    if pooled_e:
        lines += ["", "Beam FE, seeds pooled (first FE-selection graphs of each seed)", "",
                  "| Generator | Method | subset | graphs | Error E | R2 (E,G) | E +-20% |", "|---|---|---|---|---|---|---|"]
        for (name, m, subset), (Ps, gts) in pooled_e.items():
            P, gt = np.concatenate(Ps), np.concatenate(gts)
            r = fe_summary(P, gt, np.arange(len(gt)))
            out["fe_pooled"][f"{name}|{m}|{subset}"] = r
            if r["graphs"]:
                lines.append(f"| {name} | {m} | {subset} | {r['graphs']} | x{r['error_E']:.2f} | {r['R2_EG']:.2f} | {r['E_within20']:.2f} |")
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "leakage.json"), "w"), indent=2)
    open(os.path.join(args.out, "leakage.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
