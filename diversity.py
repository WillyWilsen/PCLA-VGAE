"""Diversity of the candidate structures a generator proposes for one target.

For the first --limit test graphs, K candidates are generated per graph with the
candidate pools of fe_selection.py:
    prior    PCLA-VGAE: z sampled from the conditional prior (temperature t);
             edge diffusion: independent reverse chains (different noise)
    density  one probability map decoded with K different strut budgets
             (the pool used for best-of-K and hybrid selection in the thesis)
Reported per generator and pool (mean over graphs):
    unique         share of distinct structures among the K candidates
    jaccard_div    mean pairwise Jaccard distance |A xor B| / |A or B| between
                   distinct candidates (0 = identical, 1 = no strut in common)
    f1_first / f1_mean / f1_oracle   F1 to the dataset structure of candidate 0,
                   averaged over the K candidates, and of the best candidate
    struts_cv      coefficient of variation of the strut count
With --fe also (beam FE of every distinct candidate, same settings as the thesis):
    E_spread       10 ** (interquartile range of mean log10 E over the candidates)
    within20       share of candidates whose E1-E3 are all within +-20 % of FE(gt)
    any_within20   share of graphs with at least one such candidate

Example (PowerShell, pcla_vgae folder)
    python diversity.py --limit 200 --K 20 --pools prior density --fe `
        --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" `
        --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" `
        --out experiments/results/diversity
"""

import os

# one BLAS thread per process: many workers with full BLAS thread pools exhaust memory on Windows
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from argparse import Namespace
from multiprocessing import Pool

import numpy as np

from fe_metrics import MECH_FLOOR, fe_props, upper_edges
from fe_selection import load_generator
from topology import edge_scores

T20 = np.log10(1.2)


def true_adj(d):
    n = d.num_nodes
    A = np.zeros((n, n), np.uint8)
    A[d.edge_index[0].numpy(), d.edge_index[1].numpy()] = 1
    A = A | A.T
    np.fill_diagonal(A, 0)
    return A


def graph_stats(adjs, Y):
    n = len(Y)
    iu = np.triu_indices(n, 1)
    vecs = [np.asarray(A)[iu].astype(bool) for A in adjs]
    y = Y[iu].astype(bool)
    keys = {v.tobytes(): v for v in vecs}
    uniq = list(keys.values())
    if len(uniq) > 1:
        jd = []
        for a in range(len(uniq)):
            for b in range(a + 1, len(uniq)):
                inter = (uniq[a] & uniq[b]).sum()
                union = (uniq[a] | uniq[b]).sum()
                jd.append(1 - inter / max(union, 1))
        jdiv = float(np.mean(jd))
    else:
        jdiv = 0.0
    f1s = [edge_scores(v, y)["f1"] for v in vecs]
    counts = np.array([v.sum() for v in vecs], float)
    return {
        "unique": len(uniq) / len(vecs),
        "jaccard_div": jdiv,
        "f1_first": f1s[0],
        "f1_mean": float(np.mean(f1s)),
        "f1_oracle": float(np.max(f1s)),
        "struts_cv": float(counts.std() / max(counts.mean(), 1e-9)),
    }, uniq


def fe_stats(P, gt):
    ok = P[:, :6].min(1) >= MECH_FLOOR
    if not ok.any():
        return {"E_spread": np.nan, "within20": 0.0, "any_within20": 0.0}
    le = np.log10(np.maximum(P[ok, :3], MECH_FLOOR)).mean(1)
    q1, q3 = np.percentile(le, [25, 75])
    d = np.abs(np.log10(np.maximum(P[:, :3], MECH_FLOOR) / np.maximum(gt[:3], MECH_FLOOR)))
    w = (d <= T20).all(1) & ok
    return {"E_spread": float(10 ** (q3 - q1)), "within20": float(w.mean()), "any_within20": float(w.any())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcla", nargs="*", default=[], help="NAME=checkpoint")
    ap.add_argument("--diffusion", nargs="*", default=[], help="NAME=checkpoint")
    ap.add_argument("--sample-steps", type=int, default=1)
    ap.add_argument("--pools", nargs="+", default=["prior", "density"], choices=["prior", "density"])
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--fe", action="store_true", help="beam FE of every distinct candidate")
    ap.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="experiments/results/diversity")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch

    from data import build_dataloaders

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    gens = [("pcla", s) for s in args.pcla] + [("diffusion", s) for s in args.diffusion]
    test, gt_fe, results = None, None, {}
    for kind, spec in gens:
        name, ck = spec.split("=", 1)
        ns = Namespace(generator=kind, checkpoint=ck, sample_steps=args.sample_steps,
                       temperature=args.temperature, candidates="density")
        cfg, settings, cands = load_generator(ns, device)
        if test is None:
            _, _, loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"])
            test = [loader.dataset[i] for i in range(min(args.limit, len(loader.dataset)))]
            if args.fe:
                jobs = [(d.frac_coords.numpy().astype(float), upper_edges(true_adj(d)),
                         d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float))
                        for d in test]
                with Pool(args.workers) as pool:
                    gt_fe = np.array(pool.map(fe_props, jobs, chunksize=4))
        for pool_name in args.pools:
            ns.candidates = pool_name
            rows, jobs, owner = [], [], []
            for i, d in enumerate(test):
                adjs, _ = cands(d, args.K, args.seed + i)
                r, uniq = graph_stats(adjs, true_adj(d))
                rows.append(r)
                if args.fe:
                    n = d.num_nodes
                    for v in uniq:
                        A = np.zeros((n, n), np.uint8)
                        A[np.triu_indices(n, 1)] = v
                        jobs.append((d.frac_coords.numpy().astype(float), upper_edges(A | A.T),
                                     d.lengths.reshape(-1).numpy().astype(float),
                                     d.angles.reshape(-1).numpy().astype(float)))
                        owner.append(i)
            if args.fe:
                with Pool(args.workers) as pool:
                    P = np.array(pool.map(fe_props, jobs, chunksize=4))
                owner = np.array(owner)
                for i, r in enumerate(rows):
                    r.update(fe_stats(P[owner == i], gt_fe[i]))
            keys = rows[0].keys()
            summ = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
            results[f"{name} [{pool_name}]"] = summ
            print(f"{name} [{pool_name}]: " + ", ".join(f"{k} {v:.3f}" for k, v in summ.items()), flush=True)

    cols = list(next(iter(results.values())).keys())
    lines = [f"{len(test)} test graphs, K = {args.K} candidates per graph, temperature {args.temperature}", "",
             "| Generator [pool] | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, r in results.items():
        lines.append(f"| {k} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    with open(os.path.join(args.out, "diversity.json"), "w", encoding="utf-8") as f:
        json.dump({"K": args.K, "graphs": len(test), "temperature": args.temperature, "results": results}, f, indent=2)
    with open(os.path.join(args.out, "diversity.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
