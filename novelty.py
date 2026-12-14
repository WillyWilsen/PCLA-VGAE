"""Uniqueness and novelty of generated topologies against the training set.

Each structure is reduced to its periodic quotient graph (periodic copies of a
node merged, see metamatbench.periodic_graph) and hashed with the
Weisfeiler-Lehman graph hash (networkx); two structures with the same hash are
treated as the same topology. Geometry is ignored on purpose: the question is
whether a strut pattern is new, not whether the nodes moved.

    valid       Conn_p and DR_p both hold (connected, no dangling node)
    unique      distinct hashes / structures
    novel       structures whose hash does not occur in the training set
    exact       structures with the same hash as their own ground truth

The ground-truth test graphs are reported too: their novelty is the share of test
topologies that are genuinely absent from the training split, i.e. the ceiling a
perfect reconstruction would reach.

Example
    python novelty.py --seed 42 --predictions "PCLA-VGAE=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" "ByT5 + condition=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" --out experiments/results/novelty/novelty_seed42.json
"""

import argparse
import json
import os

import networkx as nx
import numpy as np

from data import load_metamaterial_dataset, split_dataset
from metamatbench import periodic_connected, periodic_dangling, periodic_graph
from predictions import load_predictions


def topo_hash(frac, edges, iterations=4):
    edges = np.asarray(edges).reshape(-1, 2)
    n_rep, struts = periodic_graph(frac, edges)
    G = nx.Graph()
    G.add_nodes_from(range(n_rep))
    for a, b, *_ in struts:
        a, b = int(a), int(b)
        if G.has_edge(a, b):
            G[a][b]["m"] += 1
        else:
            G.add_edge(a, b, m=1)
    for u, v in G.edges:
        G[u][v]["m"] = str(G[u][v]["m"])
    loops = sum(1 for a, b, *_ in struts if int(a) == int(b))
    return f"{nx.weisfeiler_lehman_graph_hash(G, edge_attr='m', iterations=iterations)}-{n_rep}-{loops}"


def upper(edge_index):
    e = np.asarray(edge_index).T
    e = e[e[:, 0] < e[:, 1]]
    return np.unique(e, axis=0)


def stats(hashes, valid, train_set, gt_hashes=None):
    h = np.array(hashes)
    out = {
        "structures": len(h),
        "valid": float(np.mean(valid)),
        "unique": float(len(set(h)) / max(len(h), 1)),
        "novel": float(np.mean([x not in train_set for x in h])),
        "novel_and_valid": float(np.mean([(x not in train_set) and v for x, v in zip(h, valid)])),
    }
    if gt_hashes is not None:
        out["exact"] = float(np.mean([a == b for a, b in zip(h, gt_hashes)]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", nargs="+", required=True, help="label=path.npz (or just path)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="experiments/results/novelty/novelty.json")
    args = ap.parse_args()

    train, _, test = split_dataset(load_metamaterial_dataset(), seed=args.seed)
    train_set = {topo_hash(d.frac_coords.numpy(), upper(d.edge_index.numpy())) for d in train}
    print(f"{len(train)} training graphs, {len(train_set)} distinct training topologies")

    preds = {}
    for item in args.predictions:
        label, path = item.rsplit("=", 1) if "=" in item else (os.path.basename(item), item)
        preds[label] = load_predictions(path)[0]
    common = sorted(set.intersection(*[set(p) for p in preds.values()]))
    print(f"{len(common)} test graphs common to all prediction files")

    gt_h, gt_v = [], []
    for i in common:
        d = test[i]
        frac, e = d.frac_coords.numpy(), upper(d.edge_index.numpy())
        gt_h.append(topo_hash(frac, e))
        gt_v.append(periodic_connected(frac, e) and not periodic_dangling(frac, e))
    res = {"ground truth (test)": stats(gt_h, gt_v, train_set)}
    for label, p in preds.items():
        hs, vs = [], []
        for i in common:
            frac, e = test[i].frac_coords.numpy(), p[i][1]
            hs.append(topo_hash(frac, e))
            vs.append(bool(len(e)) and periodic_connected(frac, e) and not periodic_dangling(frac, e))
        res[label] = stats(hs, vs, train_set, gt_h)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"seed": args.seed, "graphs": len(common), "train_topologies": len(train_set), "methods": res},
              open(args.out, "w"), indent=2)
    print(f"{'method':28s} {'valid':>6s} {'unique':>7s} {'novel':>6s} {'nov+val':>8s} {'exact':>6s}")
    for label, r in res.items():
        print(f"{label:28s} {r['valid']:6.3f} {r['unique']:7.3f} {r['novel']:6.3f} {r['novel_and_valid']:8.3f} "
              f"{r.get('exact', float('nan')):6.3f}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
