"""Edge decoding: from pair probabilities to a binary strut set.

Every function works on the upper-triangle vector (np.triu_indices(n, 1)).

Periodic decoding. In the dataset a strut on the cell boundary is listed with
all of its periodic copies, while the model scores every node pair separately.
    tie      score of a pair = mean (or max) over its periodic copies
    closure  a group of copies is either fully on or fully off
    budget   keep the best pairs up to alpha * predicted number of struts
    dangle   every periodic node class gets at least two struts
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from topology import to_matrix

DECODERS = [
    "threshold",
    "topk_or+repair",
    "edge_count+repair",
    "budget+repair",
    "topk_or+dangle+repair",
    "edge_count+dangle+repair",
    "budget+dangle+repair",
]
ALPHAS = np.round(np.arange(0.50, 1.51, 0.05), 2)


def decode_threshold(s, thr):
    return (s >= thr).astype(np.uint8)


def decode_topk_degree(s, deg, n, rule="and"):
    """Each node keeps its round(deg_i) most likely partners; an edge is kept if
    chosen by both ends ('and') or by either end ('or')."""
    P = to_matrix(s, n)
    np.fill_diagonal(P, -1.0)
    k = np.clip(np.rint(deg).astype(int), 1, max(n - 1, 1))
    M = np.argsort(np.argsort(-P, axis=1), axis=1) < k[:, None]
    M = (M & M.T) if rule == "and" else (M | M.T)
    return M[np.triu_indices(n, k=1)].astype(np.uint8)


def decode_budget(s, deg, alpha=1.0):
    """Keep the K most likely pairs, K = round(alpha * sum(predicted degree) / 2)."""
    K = int(np.clip(np.rint(alpha * deg.sum() / 2.0), 1, len(s)))
    p = np.zeros(len(s), dtype=np.uint8)
    p[np.argpartition(-s, K - 1)[:K]] = 1
    return p


def decode_edge_count(s, deg):
    return decode_budget(s, deg, 1.0)


def repair_connectivity(p, s, n):
    """Join components with the most likely cross-component pairs until the
    graph is connected (maximum-probability Kruskal step)."""
    iu = np.triu_indices(n, k=1)
    sel = p == 1
    A = csr_matrix((np.ones(int(sel.sum())), (iu[0][sel], iu[1][sel])), shape=(n, n))
    C, lab = connected_components(A, directed=False)
    if C == 1:
        return p
    la, lb = lab[iu[0]], lab[iu[1]]
    cross = np.where(la != lb)[0]
    cross = cross[np.argsort(-s[cross])]
    lo, hi = np.minimum(la[cross], lb[cross]), np.maximum(la[cross], lb[cross])
    _, first = np.unique(lo * C + hi, return_index=True)
    parent = np.arange(C)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    p, comps = p.copy(), C
    for idx in cross[np.sort(first)]:
        ra, rb = find(la[idx]), find(lb[idx])
        if ra != rb:
            parent[ra] = rb
            p[idx] = 1
            comps -= 1
            if comps == 1:
                break
    return p


def _classes(frac, tol):
    cell = np.floor(frac + tol)
    g = frac - cell
    g[np.abs(g) < tol] = 0.0
    _, cls = np.unique(np.round(g / tol).astype(np.int64), axis=0, return_inverse=True)
    return cell, cls.reshape(-1)


def pair_groups(frac, tol=1e-5):
    """Group id per upper-triangle pair; periodic copies of one strut share an id."""
    frac = np.asarray(frac, float)
    cell, cls = _classes(frac, tol)
    iu = np.triu_indices(len(frac), k=1)
    a, b = cls[iu[0]], cls[iu[1]]
    off = (cell[iu[1]] - cell[iu[0]]).astype(np.int64)
    k1, k2 = np.column_stack([a, b, off]), np.column_stack([b, a, -off])
    diff = k1 - k2
    sign = diff[np.arange(len(diff)), np.argmax(diff != 0, axis=1)]
    key = np.where((sign > 0)[:, None], k2, k1)
    _, gid = np.unique(key, axis=0, return_inverse=True)
    return iu, gid.reshape(-1)


def group_info(frac, tol=1e-5):
    """(gid, class at end a, class at end b, number of periodic node classes)."""
    frac = np.asarray(frac, float)
    iu, gid = pair_groups(frac, tol)
    _, cls = _classes(frac, tol)
    G = gid.max() + 1
    ga, gb = np.zeros(G, int), np.zeros(G, int)
    ga[gid], gb[gid] = cls[iu[0]], cls[iu[1]]
    return gid, ga, gb, int(cls.max() + 1)


def tie(s, gid, how="mean"):
    G = gid.max() + 1
    if how == "mean":
        g = np.bincount(gid, weights=s, minlength=G) / np.maximum(np.bincount(gid, minlength=G), 1)
    elif how == "max":
        g = np.full(G, -np.inf)
        np.maximum.at(g, gid, s)
    else:
        raise ValueError(how)
    return g[gid].astype(np.float32)


def closure(p, gid):
    on = np.bincount(gid, weights=p.astype(float), minlength=gid.max() + 1) > 0
    return on[gid].astype(np.uint8)


def consistency(p, gid):
    """Share of the selected multi-copy groups that are complete."""
    G = gid.max() + 1
    cnt = np.bincount(gid, minlength=G)
    sel = np.bincount(gid, weights=p.astype(float), minlength=G)
    multi = (cnt > 1) & (sel > 0)
    return float(np.mean(sel[multi] == cnt[multi])) if multi.any() else np.nan


def fix_dangling(p, s, info, min_deg=2):
    """Add, for every periodic node class with fewer than `min_deg` struts, its
    most likely missing strut group."""
    gid, ga, gb, R = info
    G = gid.max() + 1
    on = np.bincount(gid, weights=p.astype(float), minlength=G) > 0
    gs = np.full(G, -np.inf)
    np.maximum.at(gs, gid, s)
    deg = np.bincount(ga[on], minlength=R) + np.bincount(gb[on], minlength=R)
    for _ in range(2 * R):
        low = np.where(deg < min_deg)[0]
        if not len(low):
            break
        changed = False
        for r in low[np.argsort(deg[low])]:
            if deg[r] >= min_deg:
                continue
            cand = np.where(~on & ((ga == r) | (gb == r)))[0]
            if not len(cand):
                continue
            c = cand[np.argmax(gs[cand])]
            on[c] = True
            deg[ga[c]] += 1
            deg[gb[c]] += 1
            changed = True
        if not changed:
            break
    return on[gid].astype(np.uint8)


def decode(s, deg, n, gid, variant, decoder, thr=0.5, alpha=1.0, info=None):
    """variant 'raw' | 'tie_mean' | 'tie_max'; decoder from DECODERS (or 'topk_and').
    '+dangle' needs info = group_info(frac)."""
    tied = variant != "raw"
    if tied:
        s = tie(s, gid, variant.split("_")[1])
    base = decoder.replace("+repair", "").replace("+dangle", "")
    if base == "threshold":
        p = decode_threshold(s, thr)
    elif base in ("topk_or", "topk_and"):
        p = decode_topk_degree(s, deg, n, base.split("_")[1])
    elif base == "edge_count":
        p = decode_edge_count(s, deg)
    elif base == "budget":
        p = decode_budget(s, deg, alpha)
    else:
        raise ValueError(decoder)
    if tied:
        p = closure(p, gid)
    if "+dangle" in decoder:
        if info is None:
            raise ValueError("'+dangle' needs info=group_info(frac)")
        p = fix_dangling(p, s, info)
    if decoder.endswith("+repair"):
        p = repair_connectivity(p, s, n)
        if tied:
            p = closure(p, gid)
    return p


def decode_matrix(prob, deg, frac, variant, decoder, thr=0.5, alpha=1.0):
    """n x n probabilities -> symmetric 0/1 adjacency."""
    n = prob.shape[0]
    s = np.maximum(prob, prob.T)[np.triu_indices(n, k=1)].astype(np.float32)
    info = group_info(frac)
    p = decode(s, np.asarray(deg).reshape(-1), n, info[0], variant, decoder, thr, alpha, info)
    return to_matrix(p.astype(np.uint8), n)
