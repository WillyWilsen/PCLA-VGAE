"""Topology metrics on undirected graphs (upper-triangle vectors).

A graph record used by the evaluation scripts is a dict
    n          number of nodes
    y          true edges on np.triu_indices(n, 1)  (uint8)
    dist       pair distances, same order
    <mode>     edge probabilities, same order
    deg_<mode> predicted node degrees [n]
"""

import csv
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLDS = np.round(np.arange(0.50, 0.996, 0.005), 3)


def to_matrix(upper, n):
    m = np.zeros((n, n), dtype=upper.dtype)
    m[np.triu_indices(n, k=1)] = upper
    return m + m.T


def undirected(matrix):
    out = np.maximum(matrix, matrix.T).astype(np.uint8)
    np.fill_diagonal(out, 0)
    return out


def n_components(p_upper, n):
    iu = np.triu_indices(n, k=1)
    sel = p_upper == 1
    A = csr_matrix((np.ones(int(sel.sum())), (iu[0][sel], iu[1][sel])), shape=(n, n))
    return connected_components(A, directed=False)[0]


def f1_per_threshold(s, y, thresholds=THRESHOLDS):
    pred = s[:, None] >= thresholds[None, :]
    tp = (pred & (y[:, None] == 1)).sum(0)
    fp, fn = pred.sum(0) - tp, y.sum() - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def edge_scores(p, y):
    """Precision, recall, F1 and the link accuracy of Khanghah et al.
    (share of the true edges that are predicted: TP / |E_true|)."""
    tp = int((p & y).sum())
    P, R = tp / max(int(p.sum()), 1), tp / max(int(y.sum()), 1)
    return {
        "precision": P,
        "recall": R,
        "f1": 2 * P * R / max(P + R, 1e-12),
        "link_accuracy": R,
        "edge_ratio": p.sum() / max(y.sum(), 1),
    }


def metrics_from_pred(p, r, mode):
    """p: predicted upper-triangle edges (uint8) for record r."""
    s, y, n = r[mode], r["y"], r["n"]
    deg = to_matrix(p.astype(np.int32), n).sum(1)
    ok = 0 < y.sum() < len(y)
    out = edge_scores(p, y)
    out.update(
        {
            "ap": average_precision_score(y, s) if ok else np.nan,
            "auc": roc_auc_score(y, s) if ok else np.nan,
            "connected": float(n_components(p, n) == 1),
            "isolated_rate": float(np.mean(deg == 0)),
            "strut_length_ratio": float(
                r["dist"][p == 1].sum() / max(r["dist"][y == 1].sum(), 1e-12)
            ),
        }
    )
    return out


def score_graph(pred, truth, prob=None):
    """Per-graph scores from n x n matrices (used during training)."""
    pred, truth = undirected(pred), undirected(truth)
    n = truth.shape[0]
    upper = np.triu_indices(n, k=1)
    y_true, y_pred = truth[upper], pred[upper]
    deg_t, deg_p = truth.sum(1).astype(float), pred.sum(1).astype(float)
    row = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "positive_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "node_coverage": float(np.mean(deg_p > 0)) if n else 0.0,
        "degree_mae": float(np.mean(np.abs(deg_p - deg_t))) if n else 0.0,
        "edge_ratio": float(y_pred.sum() / max(y_true.sum(), 1)),
    }
    if prob is not None:
        s = np.maximum(prob, prob.T)[upper]
        ok = 0 < y_true.sum() < len(y_true)
        row["ap"] = float(average_precision_score(y_true, s)) if ok else np.nan
        row["auc"] = float(roc_auc_score(y_true, s)) if ok else np.nan
    return row


def choose_threshold(records, mode):
    f1 = np.mean([f1_per_threshold(r[mode], r["y"]) for r in records], 0)
    k = int(np.argmax(f1))
    return float(THRESHOLDS[k]), float(f1[k])


def gt_reference(records):
    return {"connected": float(np.mean([n_components(r["y"], r["n"]) == 1 for r in records]))}


def summarise(rows):
    return {k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]}


def derangement(n, seed):
    perm = np.random.default_rng(seed).permutation(n)
    return np.where(perm == np.arange(n), (perm + 1) % n, perm)


def print_table(results, title):
    print(f"\n{title}")
    hdr = (
        f"{'mode / decoder':<40}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}"
        f"{'edge':>7}{'conn':>7}{'iso':>7}{'len':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        print(
            f"{name:<40}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}"
            f"{r['ap']:>7.3f}{r['edge_ratio']:>7.3f}{r['connected']:>7.3f}"
            f"{r['isolated_rate']:>7.3f}{r['strut_length_ratio']:>7.3f}"
        )


def save(out_json, out_csv, payload, per_graph):
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if per_graph:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_graph[0]))
            w.writeheader()
            w.writerows(per_graph)
