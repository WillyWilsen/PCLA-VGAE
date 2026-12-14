"""Qualitative examples for the paper: ground truth, single generation and the best
of K FE-evaluated candidates for three representative test cells.

The cells are not hand-picked: among the first --limit test cells of the split,
the script takes those whose single-generation Young's modulus error lies at the
25th, 50th and 75th percentile (lower quartile, median, upper quartile).
Candidates are the density pool of fe_selection.py (candidate 0 = ordinary
generation), scored by the FE objective of fe_search.py against the beam FE of the
ground truth, exactly as in the FE-selection experiment.

Output (--out): fig_examples.pdf / .png and examples.json (indices, F1, errors).

Example (PowerShell, Thesis folder)
    python paper_examples.py --checkpoint experiments/pcla_vgae_seed42/best.pt `
        --limit 100 --K 50 --workers 4 --out experiments/results/examples
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from fe_metrics import MECH_FLOOR, fe_props, upper_edges  # noqa: E402
from fe_search import objective  # noqa: E402
from visualize import (  # noqa: E402
    C_BOX,
    C_FN,
    C_FP,
    C_TP,
    NODE_TYPE_COLORS,
    NODE_TYPE_NAMES,
    _draw_edges,
    _draw_nodes,
    _style_axis,
    box_segments,
    edge_sets,
    edges_from_adj,
    lattice_from_params,
    lattice_matrix,
    metrics,
    node_types,
    undirected,
)

plt.rcParams["axes.unicode_minus"] = False


def e_error(p, ref):
    """Factor error of the three Young's moduli (10^mean |log10 E/E_ref|)."""
    pm = np.maximum(p[:3], MECH_FLOOR)
    rm = np.maximum(ref[:3], MECH_FLOOR)
    return float(10 ** np.mean(np.abs(np.log10(pm / rm))))


def score_candidates(job):
    """FE of every distinct candidate; returns (props, J) per candidate."""
    frac, lengths, angles, target, adjs = job
    cache, P, J = {}, [], []
    for A in adjs:
        key = upper_edges(A).tobytes()
        if key not in cache:
            p = fe_props((frac, upper_edges(A), lengths, angles))
            cache[key] = (p, objective(p, target))
        P.append(cache[key][0])
        J.append(cache[key][1])
    return np.array(P), np.array(J)


def gt_fe(job):
    return fe_props(job)


def draw_cell(ax, coords, L, ntype, adj, truth, title, elev, azim):
    for p, q in box_segments(L):
        ax.plot(*zip(p, q), color=C_BOX, lw=0.6, ls=(0, (4, 3)))
    if truth is None:
        _draw_edges(ax, coords, edges_from_adj(adj), "#2b2b2b", 1.3)
    else:
        tp, fp, fn = edge_sets(adj, truth)
        _draw_edges(ax, coords, fn, C_FN, 0.9, ls=(0, (2, 2)), alpha=0.8)
        _draw_edges(ax, coords, tp, C_TP, 1.3)
        _draw_edges(ax, coords, fp, C_FP, 1.3)
    _draw_nodes(ax, coords, ntype, size=9)
    pts = np.vstack([coords] + [np.array(s) for s in box_segments(L)])
    _style_axis(ax, pts, "", elev, azim, False)
    ax.set_title(title, fontsize=8.5, pad=0, linespacing=1.25)


def plot(rows, path, elev, azim):
    fig = plt.figure(figsize=(7.2, 2.45 * len(rows) + 1.0))
    for r, row in enumerate(rows):
        cols = [
            (row["truth"], None, f"Ground truth\n{row['n_struts']} struts"),
            (row["gen"], row["truth"],
             f"Single generation\nF1 {row['f1_gen']:.2f}, E error x{row['err_gen']:.2f}"),
            (row["best"], row["truth"],
             f"Best of {row['K']} (beam FE)\nF1 {row['f1_best']:.2f}, E error x{row['err_best']:.2f}"),
        ]
        for c, (adj, truth, title) in enumerate(cols):
            ax = fig.add_subplot(len(rows), 3, 3 * r + c + 1, projection="3d")
            draw_cell(ax, row["coords"], row["L"], row["ntype"], adj, truth, title, elev, azim)
        fig.text(0.005, 1 - (r + 0.5) / len(rows) * (1 - 0.5 / fig.get_figheight()),
                 row["label"], rotation=90, va="center", ha="left", fontsize=8.5)
    handles = [
        Line2D([], [], color=C_TP, lw=1.5, label="correct strut"),
        Line2D([], [], color=C_FP, lw=1.5, label="extra strut"),
        Line2D([], [], color=C_FN, lw=1.0, ls=(0, (2, 2)), label="missing strut"),
    ] + [
        Line2D([], [], marker="o", ls="", color=NODE_TYPE_COLORS[i], label=f"{NODE_TYPE_NAMES[i]} node")
        for i in range(4)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 0.5 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(),
                        wspace=0.0, hspace=0.25)
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=300)
    plt.close(fig)


def main():
    import torch

    from data import build_dataloaders
    from fe_selection import graph_inputs, model_candidates
    from inference import decoder_settings
    from model import load_checkpoint

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="PCLA-VGAE best.pt")
    ap.add_argument("--limit", type=int, default=100, help="test cells to choose from")
    ap.add_argument("--K", type=int, default=50, help="candidates (FE evaluations) per cell")
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--indices", type=int, nargs="*", default=None,
                    help="use these test indices instead of the quantile choice")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--elev", type=float, default=20)
    ap.add_argument("--azim", type=float, default=-60)
    ap.add_argument("--out", default="experiments/results/examples")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_checkpoint(args.checkpoint, device)
    model.eval()
    cfg = ck["config"]
    settings = decoder_settings(args.checkpoint, "generation")
    _, _, test_loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1,
                                          seed=cfg["seed"])
    test = test_loader.dataset
    pool_idx = list(args.indices) if args.indices else list(range(min(args.limit, len(test))))

    print(f"generating {args.K} candidates for {len(pool_idx)} test cells (split seed {cfg['seed']})")
    cand, jobs_gt = {}, []
    for i in pool_idx:
        d = test[i]
        adjs, _ = model_candidates(model, d, device, settings, args.K, 1.0, i, "density")
        cand[i] = [undirected(a) for a in adjs]
        jobs_gt.append(graph_inputs(d))

    with Pool(args.workers) as pool:
        ref = dict(zip(pool_idx, pool.map(gt_fe, jobs_gt)))
        if args.indices:
            chosen = list(args.indices)
            labels = [f"test cell {i}" for i in chosen]
        else:
            errs = []
            for i in pool_idx:
                frac, _, lengths, angles = graph_inputs(test[i])
                p = fe_props((frac, upper_edges(cand[i][0]), lengths, angles))
                errs.append(e_error(p, ref[i]))
            errs = np.array(errs)
            order = np.argsort(errs)
            chosen, labels = [], []
            names = {0.25: "lower-quartile error", 0.5: "median error", 0.75: "upper-quartile error"}
            for q in args.quantiles:
                k = order[int(round(q * (len(order) - 1)))]
                chosen.append(pool_idx[k])
                labels.append(names.get(q, f"{int(q * 100)}th percentile error"))
        jobs = []
        for i in chosen:
            frac, _, lengths, angles = graph_inputs(test[i])
            jobs.append((frac, lengths, angles, ref[i], cand[i]))
        scored = pool.map(score_candidates, jobs)

    rows, summary = [], []
    for i, label, (P, J) in zip(chosen, labels, scored):
        d = test[i]
        n = d.num_nodes
        truth = np.zeros((n, n), np.uint8)
        ei = d.edge_index.numpy()
        truth[ei[0], ei[1]] = 1
        truth = undirected(truth)
        b = int(np.argmin(J))
        coords = d.cart_coords.numpy().astype(float)
        L = lattice_matrix(d.vector.numpy())
        if L is None:
            L = lattice_from_params(d.lengths.numpy(), d.angles.numpy())
        row = {
            "label": f"Test cell {i}\n({label})",
            "coords": coords,
            "L": L,
            "ntype": node_types(d, n),
            "truth": truth,
            "gen": cand[i][0],
            "best": cand[i][b],
            "K": args.K,
            "n_struts": int(np.triu(truth, 1).sum()),
            "f1_gen": metrics(cand[i][0], truth)["f1"],
            "f1_best": metrics(cand[i][b], truth)["f1"],
            "err_gen": e_error(P[0], ref[i]),
            "err_best": e_error(P[b], ref[i]),
        }
        rows.append(row)
        summary.append({k: v for k, v in row.items() if k in
                        ("label", "K", "n_struts", "f1_gen", "f1_best", "err_gen", "err_best")}
                       | {"test_index": int(i), "best_candidate": b, "unique_candidates": int(len(set(
                           upper_edges(a).tobytes() for a in cand[i])))})
        print(f"cell {i:5d} ({label}): generation F1 {row['f1_gen']:.3f} x{row['err_gen']:.2f} | "
              f"best of {args.K} F1 {row['f1_best']:.3f} x{row['err_best']:.2f}")

    path = os.path.join(args.out, "fig_examples")
    plot(rows, path, args.elev, args.azim)
    with open(os.path.join(args.out, "examples.json"), "w", encoding="utf-8") as fh:
        json.dump({"checkpoint": os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint))),
                   "split_seed": cfg["seed"], "limit": args.limit, "K": args.K,
                   "selection": "indices" if args.indices else f"quantiles {args.quantiles}",
                   "cells": summary}, fh, indent=2)
    print(f"saved {path}.pdf / .png and examples.json")


if __name__ == "__main__":
    main()
