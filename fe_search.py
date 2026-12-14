"""FE objective, FE-guided strut refinement and strut transfer from training cells.

Objective (lower is better)
    J = mean_k (log10 M_k - log10 M_k*)^2      six moduli
      + W_NU * mean_k (nu_k - nu_k*)^2         six Poisson ratios
      + MECH_PENALTY                           if the structure is a mechanism

Transfer: the struts of a training cell with close target properties are carried
onto the test nodes by a one-to-one (Hungarian) node assignment in the test cell.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from decoding import pair_groups
from fe_metrics import MECH_FLOOR, NU_CLIP, fe_props

W_NU = 0.25
MECH_PENALTY = 10.0


def objective(p, target):
    if p[:6].min() < MECH_FLOOR:
        return MECH_PENALTY + 1.0
    le = np.log10(np.maximum(p[:6], MECH_FLOOR)) - np.log10(np.maximum(target[:6], MECH_FLOOR))
    nu = np.clip(p[6:], -NU_CLIP, NU_CLIP) - np.clip(target[6:], -NU_CLIP, NU_CLIP)
    return float(np.mean(le**2) + W_NU * np.nanmean(nu**2))


def _fe_of_groups(on, iu, gid, frac, lengths, angles):
    sel = on[gid]
    return fe_props((frac, np.column_stack([iu[0][sel], iu[1][sel]]), lengths, angles))


def refine_one(job):
    """Steepest descent on strut groups (periodic copies flipped together).

    job = (frac, lengths, angles, start_adj, score, target, budget, n_cand);
    the candidate moves are the n_cand most likely missing groups and the n_cand
    least likely present groups under `score`."""
    frac, lengths, angles, start, score, target, budget, n_cand = job
    n = len(frac)
    iu, gid = pair_groups(frac)
    G = gid.max() + 1
    gscore = np.full(G, -np.inf)
    np.maximum.at(gscore, gid, score[iu])
    on = np.zeros(G, bool)
    on[gid[start[iu] > 0]] = True

    p_cur = _fe_of_groups(on, iu, gid, frac, lengths, angles)
    j_cur = objective(p_cur, target)
    p_start, j_start = p_cur.copy(), j_cur
    evals, flips = 1, 0
    order = np.argsort(-gscore)
    while evals < budget:
        moves = [g for g in order if not on[g]][:n_cand] + [g for g in order[::-1] if on[g]][
            :n_cand
        ]
        best = (j_cur, None, None)
        for g in moves:
            if evals >= budget:
                break
            on[g] = ~on[g]
            p = _fe_of_groups(on, iu, gid, frac, lengths, angles)
            on[g] = ~on[g]
            evals += 1
            j = objective(p, target)
            if j < best[0] - 1e-9:
                best = (j, g, p)
        if best[1] is None:
            break
        on[best[1]] = ~on[best[1]]
        j_cur, p_cur = best[0], best[2]
        flips += 1

    A = np.zeros((n, n), np.uint8)
    sel = on[gid]
    A[iu[0][sel], iu[1][sel]] = 1
    return {
        "adj": A + A.T,
        "p_start": p_start,
        "p_end": p_cur,
        "j_start": j_start,
        "j_end": j_cur,
        "evals": evals,
        "flips": flips,
    }


def adj_of(d):
    n = d.frac_coords.shape[0]
    A = np.zeros((n, n), np.uint8)
    ei = d.edge_index.numpy()
    A[ei[0], ei[1]] = 1
    return A | A.T


def map_nodes(frac_src, frac_dst, L_dst):
    """Source node -> destination node: Hungarian assignment where possible,
    nearest node for the remaining source nodes. Returns (map, mean cost)."""
    xs, xd = np.asarray(frac_src) @ L_dst, np.asarray(frac_dst) @ L_dst
    D = np.sqrt(((xs[:, None] - xd[None]) ** 2).sum(-1))
    r, c = linear_sum_assignment(D)
    m = D.argmin(1)
    m[r] = c
    cost = float(D[np.arange(len(m)), m].mean() / np.cbrt(abs(np.linalg.det(L_dst))))
    return m, cost


def transfer_edges(edge_index, m, n_dst):
    e = m[np.asarray(edge_index).T]
    e = e[e[:, 0] != e[:, 1]]
    A = np.zeros((n_dst, n_dst), np.uint8)
    A[e[:, 0], e[:, 1]] = 1
    return A | A.T


def candidate_pool(dist, tr_n, n_nodes, count_tol, k):
    """The k training cells closest in properties among those with a node count
    within +-count_tol; filled up by the closest node counts if too few pass."""
    idx = np.arange(len(dist))
    if count_tol >= 0:
        ok = np.abs(tr_n - n_nodes) <= count_tol * n_nodes
        if ok.sum() >= k:
            idx = idx[ok]
        else:
            idx = np.lexsort((dist, np.abs(tr_n - n_nodes)))[: max(k, int(ok.sum()))]
    return idx[np.argsort(dist[idx])[:k]]
