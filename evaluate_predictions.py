"""Compare methods on identical test graphs with identical metrics.

Every method is read from the common prediction format (predictions.py), so
PCLA-VGAE, the DVGAE baseline, the ByT5 baseline and the reference rows go
through exactly the same code:
    topology   link accuracy of Khanghah et al. (TP / true edges), precision,
               recall, F1, edge ratio (upper triangle, undirected)
    validity   Conn, DR (MetamatBench), Conn_p, DR_p (periodic-aware), cons
    FE         one beam-FE evaluation per structure against FE(ground truth):
               median E error factor, R2 over the six moduli, share of E within
               +-20 %, bias of E, mechanisms (first --fe-limit test graphs)
By default only graphs present in every prediction file are used.

Example
    python evaluate_predictions.py --seed 42 --predictions experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz experiments/dvgae_seed42/predictions/dvgae_nodes_tuned.npz experiments/byt5_cond_seed42/predictions/byt5_cond.npz --fe-results experiments/pcla_vgae_seed42/fe_selection/sample_fe_properties.npz --out-dir experiments/results/comparison/seed42
"""

import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np

from decoding import consistency, group_info
from fe_beam import FE_VERSION
from fe_metrics import fe_props, knn_adj, upper_edges
from fe_metrics import summarise as fe_summarise
from metamatbench import validity_row
from predictions import load_predictions, to_adjacency
from result_stats import describe
from topology import edge_scores

TOPO_KEYS = ("link_accuracy", "precision", "recall", "f1", "edge_ratio")
VALID_KEYS = ("Conn", "DR", "Conn_p", "DR_p", "cons")


def graph_inputs(d):
    return (
        d.frac_coords.numpy().astype(float),
        d.lengths.reshape(-1).numpy().astype(float),
        d.angles.reshape(-1).numpy().astype(float),
    )


def true_adjacency(d):
    n = d.num_nodes
    A = np.zeros((n, n), np.uint8)
    A[d.edge_index[0].numpy(), d.edge_index[1].numpy()] = 1
    A = A | A.T
    np.fill_diagonal(A, 0)
    return A


def structure_rows(adjs, test, index):
    rows = []
    for g in index:
        d = test[g]
        frac = graph_inputs(d)[0]
        n = d.num_nodes
        iu = np.triu_indices(n, k=1)
        y = true_adjacency(d)[iu]
        p = adjs[g][iu].astype(np.uint8)
        info = group_info(frac)
        r = edge_scores(p.astype(bool), y.astype(bool))
        r.update(validity_row(p, n, frac, info[0], y, consistency))
        rows.append(r)
    return rows


def fe_of(adjs, test, index, workers):
    jobs = [
        (graph_inputs(test[g])[0], upper_edges(adjs[g]), *graph_inputs(test[g])[1:]) for g in index
    ]
    with Pool(workers) as pool:
        return np.array(pool.map(fe_props, jobs, chunksize=4))


def reference(test, n, workers, path, seed):
    if path and os.path.exists(path):
        z = np.load(path)
        ver = int(z["fe_version"]) if "fe_version" in z.files else 1
        if int(z["seed"]) == int(seed) and len(z["gt"]) >= n and ver == FE_VERSION:
            return z["gt"][:n]
        print(f"{path} does not match seed {seed} / {n} graphs / solver v{FE_VERSION}; recomputing")
    adjs = {g: true_adjacency(test[g]) for g in range(n)}
    gt = fe_of(adjs, test, range(n), workers)
    return gt


def fmt(x, digits=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main():
    from data import build_dataloaders

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--predictions", nargs="+", required=True, help="prediction files, optionally LABEL=path"
    )
    ap.add_argument("--seed", type=int, required=True, help="split seed of the predictions")
    ap.add_argument("--train-size", type=int, default=8000)
    ap.add_argument("--valid-size", type=int, default=2000)
    ap.add_argument(
        "--fe-limit",
        type=int,
        default=500,
        help="FE on test graphs with index < fe-limit (0 = no FE)",
    )
    ap.add_argument(
        "--reference", default=None, help="reference_fe.npz of fe_selection.py for the same seed"
    )
    ap.add_argument(
        "--fe-results",
        default=None,
        help="sample_fe_properties.npz: adds FE-search rows of PCLA-VGAE",
    )
    ap.add_argument(
        "--fe-keys",
        nargs="*",
        default=["model_best1", "model_best50", "mix_best50", "transfer_best50"],
    )
    ap.add_argument("--knn-k", type=int, default=3)
    ap.add_argument(
        "--all-graphs",
        action="store_true",
        help="evaluate every method on its own graphs instead of the common set",
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out-dir", default="comparison")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    _, _, test_loader = build_dataloaders(
        args.train_size, args.valid_size, batch_size=1, seed=args.seed
    )
    test = test_loader.dataset

    methods = {}
    for item in args.predictions:
        label, path = item.rsplit("=", 1) if "=" in item else (None, item)
        graphs, meta = load_predictions(path)
        if int(meta.get("seed", args.seed)) != args.seed:
            raise ValueError(f"{path}: split seed {meta.get('seed')} != {args.seed}")
        label = label or os.path.splitext(os.path.basename(path))[0]
        for g, (n, _) in graphs.items():
            if n != test[g].num_nodes:
                raise ValueError(
                    f"{path}: graph {g} has {n} nodes, test split has "
                    f"{test[g].num_nodes}; wrong seed or split?"
                )
        methods[label] = ({g: to_adjacency(n, p) for g, (n, p) in graphs.items()}, meta)
    common = sorted(set.intersection(*(set(a) for a, _ in methods.values())))
    print(f"{len(common)} test graphs common to all {len(methods)} methods")

    adj_gt = {g: true_adjacency(test[g]) for g in common}
    adj_knn = {g: knn_adj(test[g].cart_coords.numpy().astype(float), args.knn_k) for g in common}
    rows = {
        "ground truth": (adj_gt, {"task": "reference"}),
        f"kNN (k={args.knn_k})": (adj_knn, {"task": "reference, no learning"}),
        **methods,
    }

    n_fe = min(args.fe_limit, len(test))
    gt_fe = None
    if n_fe:
        gt_fe = reference(test, n_fe, args.workers, args.reference, args.seed)
        np.savez_compressed(
            os.path.join(args.out_dir, "reference_fe.npz"), gt=gt_fe, seed=args.seed,
            fe_version=FE_VERSION,
        )

    table, fe_store = {}, {}
    for label, (adjs, meta) in rows.items():
        index = sorted(adjs) if args.all_graphs and label in methods else common
        s = structure_rows(adjs, test, index)
        row = {
            "task": meta.get("task"),
            "inputs": meta.get("inputs"),
            "graphs": len(index),
            **{k: float(np.nanmean([r[k] for r in s])) for k in TOPO_KEYS + VALID_KEYS},
        }
        fe_index = [g for g in index if g < n_fe]
        if fe_index:
            P = fe_of(adjs, test, fe_index, args.workers)
            ref = gt_fe[fe_index]
            f = fe_summarise(["m"], {"m": P, "gt": ref}, ref, np.zeros(len(ref), bool), {})["m"]
            b = describe(P, ref)
            row.update(
                {
                    "fe_graphs": len(fe_index),
                    "median_E_error_factor": 10 ** f["median_logerr_E"],
                    "R2_EG": f["R2_vs_FEgt"]["mean_EG"],
                    "E_within20": b["E_within20"],
                    "bias_E_factor": b["bias_E_factor"],
                    "mechanism": b["mechanism"],
                }
            )
            if label != "ground truth" and len(fe_index) == len([g for g in common if g < n_fe]):
                fe_store[label] = P
        table[label] = row
        print(f"  {label}: done")

    fe_index = [g for g in common if g < n_fe]
    if args.fe_results and fe_index:
        z = np.load(args.fe_results)
        for k in args.fe_keys:
            if k in z.files and len(z[k]) > max(fe_index):
                P, ref = z[k][fe_index], gt_fe[fe_index]
                f = fe_summarise(["m"], {"m": P, "gt": ref}, ref, np.zeros(len(ref), bool), {})["m"]
                b = describe(P, ref)
                table[f"PCLA-VGAE + FE selection ({k})"] = {
                    "task": "generation + FE selection",
                    "graphs": len(fe_index),
                    "fe_graphs": len(fe_index),
                    "median_E_error_factor": 10 ** f["median_logerr_E"],
                    "R2_EG": f["R2_vs_FEgt"]["mean_EG"],
                    "E_within20": b["E_within20"],
                    "bias_E_factor": b["bias_E_factor"],
                    "mechanism": b["mechanism"],
                }
                fe_store[f"fe_{k}"] = P
    if fe_store:
        np.savez_compressed(
            os.path.join(args.out_dir, "fe_properties.npz"),
            gt=gt_fe[fe_index],
            graph_index=np.array(fe_index),
            **fe_store,
        )

    cols = [
        ("graphs", 0),
        ("link_accuracy", 3),
        ("precision", 3),
        ("recall", 3),
        ("f1", 3),
        ("edge_ratio", 2),
        ("Conn_p", 3),
        ("DR_p", 3),
        ("cons", 3),
        ("median_E_error_factor", 2),
        ("R2_EG", 3),
        ("E_within20", 3),
        ("bias_E_factor", 2),
        ("mechanism", 3),
    ]
    short = {
        "link_accuracy": "acc",
        "precision": "P",
        "recall": "R",
        "edge_ratio": "edge",
        "median_E_error_factor": "E err x",
        "E_within20": "E±20%",
        "bias_E_factor": "bias E",
        "mechanism": "mech",
    }
    width = max(len(k) for k in table) + 2
    print("\n" + f"{'method':<{width}}" + "".join(f"{short.get(c, c):>9}" for c, _ in cols))
    for label, r in table.items():
        print(f"{label:<{width}}" + "".join(f"{fmt(r.get(c), d):>9}" for c, d in cols))
    print("\nacc = link accuracy of Khanghah et al. (share of the true edges predicted)")

    with open(os.path.join(args.out_dir, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": args.seed,
                "common_graphs": len(common),
                "fe_graphs": len(fe_index),
                "methods": table,
                "meta": {k: m for k, (_, m) in methods.items()},
            },
            f,
            indent=2,
        )
    with open(os.path.join(args.out_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method"] + [c for c, _ in cols])
        for label, r in table.items():
            w.writerow([label] + [r.get(c, "") for c, _ in cols])
    with open(os.path.join(args.out_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("| method | " + " | ".join(short.get(c, c) for c, _ in cols) + " |\n")
        f.write("|---" * (len(cols) + 1) + "|\n")
        for label, r in table.items():
            f.write(f"| {label} | " + " | ".join(fmt(r.get(c), d) for c, d in cols) + " |\n")
    print(f"saved to {args.out_dir}")


if __name__ == "__main__":
    main()
