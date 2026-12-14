"""Where does the FE-based selection get its designs from: the model or retrieval?

Reads only the cached FE results of fe_selection.py (no dataset, no GPU):
    experiments/pcla_vgae_seed*/fe_selection/fe_cache.pkl
    experiments/pcla_vgae_seed*/fe_selection/reference_fe.npz

Per seed and pooled over seeds it reports
    pick share       in mix_best50 (25 model + 25 transfer candidates), how often
                     the selected design is a model candidate
    head-to-head     per test graph, model_best25 vs transfer_best25 on the
                     selection objective J
    error E          median E error factor of model_best25, transfer_best25, mix_best50
    by coverage      the same split by how well the training set covers the target:
                     terciles of the error of the closest-property training cell
                     (retrieval_free), easy = training set has a close match
    distinctness     Jaccard similarity of the edge sets selected by the model and
                     by transfer for the same graph (1 = identical structure), and
                     the number of distinct structures among the 50 model candidates

Example
    python selection_analysis.py --runs experiments/pcla_vgae_seed42 experiments/pcla_vgae_seed43 experiments/pcla_vgae_seed44 --out experiments/selection_analysis.json
"""

import argparse
import json
import os
import pickle

import numpy as np

from fe_metrics import prop_errors

HALF = 25


def e_factor(logerrs):
    return float(10 ** np.median(logerrs))


def jaccard(a, b):
    a, b = np.triu(a, 1) > 0, np.triu(b, 1) > 0
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def analyse(run):
    cache = pickle.load(open(os.path.join(run, "fe_selection", "fe_cache.pkl"), "rb"))
    ref = np.load(os.path.join(run, "fe_selection", "reference_fe.npz"))
    gt, retrieval = ref["gt"], ref["retrieval"]
    n = len(cache)
    rows = []
    for i, o in enumerate(cache):
        m, t = o["model"], o["transfer"]
        im, it = int(np.argmin(m["J"][:HALF])), int(np.argmin(t["J"][:HALF]))
        jm, jt = float(m["J"][im]), float(t["J"][it])
        pm, pt = m["P"][im], t["P"][it]
        rows.append({
            "model_pick": jm <= jt,
            "model_wins": jm < jt,
            "err_model": prop_errors(pm, gt[i])["logerr_E"],
            "err_transfer": prop_errors(pt, gt[i])["logerr_E"],
            "err_mix": prop_errors(pm if jm <= jt else pt, gt[i])["logerr_E"],
            "err_retrieval": prop_errors(retrieval[i], gt[i])["logerr_E"],
            "jaccard_50": jaccard(m["adj_best"][50], t["adj_best"][50]),
            "unique_model": int(m["unique"]),
        })
    return n, rows


def summarise(rows):
    a = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    out = {
        "graphs": len(rows),
        "mix50_pick_from_model": float(a["model_pick"].mean()),
        "model25_beats_transfer25": float(a["model_wins"].mean()),
        "E_error_model_best25": e_factor(a["err_model"]),
        "E_error_transfer_best25": e_factor(a["err_transfer"]),
        "E_error_mix_best50": e_factor(a["err_mix"]),
        "E_error_retrieval_free": e_factor(a["err_retrieval"]),
        "jaccard_model_vs_transfer_pick_median": float(np.median(a["jaccard_50"])),
        "jaccard_identical_share": float((a["jaccard_50"] > 0.999).mean()),
        "unique_model_candidates_mean": float(a["unique_model"].mean()),
        "by_coverage": {},
    }
    edges = np.quantile(a["err_retrieval"], [1 / 3, 2 / 3])
    bins = np.digitize(a["err_retrieval"], edges)
    for b, name in enumerate(("easy", "medium", "hard")):
        s = bins == b
        out["by_coverage"][name] = {
            "graphs": int(s.sum()),
            "retrieval_E_error": e_factor(a["err_retrieval"][s]),
            "mix50_pick_from_model": float(a["model_pick"][s].mean()),
            "E_error_model_best25": e_factor(a["err_model"][s]),
            "E_error_transfer_best25": e_factor(a["err_transfer"][s]),
            "E_error_mix_best50": e_factor(a["err_mix"][s]),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="experiments/results/selection_analysis.json")
    args = ap.parse_args()
    res, pooled = {}, []
    for run in args.runs:
        _, rows = analyse(run)
        res[os.path.basename(run.rstrip("/"))] = summarise(rows)
        pooled += rows
    res["pooled"] = summarise(pooled)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    p = res["pooled"]
    print(f"pooled over {len(args.runs)} seeds, {p['graphs']} graphs")
    print(f"  mix_best50 picks a model candidate in {100 * p['mix50_pick_from_model']:.1f} % of graphs")
    print(f"  model_best25 beats transfer_best25 in {100 * p['model25_beats_transfer25']:.1f} % of graphs")
    print(f"  E error: model25 x{p['E_error_model_best25']:.2f}, transfer25 x{p['E_error_transfer_best25']:.2f}, "
          f"mix50 x{p['E_error_mix_best50']:.2f}, retrieval x{p['E_error_retrieval_free']:.2f}")
    print(f"  Jaccard(model pick, transfer pick) median {p['jaccard_model_vs_transfer_pick_median']:.2f}, "
          f"identical {100 * p['jaccard_identical_share']:.1f} %; distinct model candidates {p['unique_model_candidates_mean']:.1f}/50")
    for name, b in p["by_coverage"].items():
        print(f"  {name:6s} (retrieval x{b['retrieval_E_error']:.2f}): model picked {100 * b['mix50_pick_from_model']:.0f} %, "
              f"model25 x{b['E_error_model_best25']:.2f}, transfer25 x{b['E_error_transfer_best25']:.2f}, mix50 x{b['E_error_mix_best50']:.2f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
