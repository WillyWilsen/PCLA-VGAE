"""Property errors of a structure against a reference property vector.

Order (MetaModulus): E1 E2 E3 G23 G13 G12 nu23 nu13 nu12 nu32 nu31 nu21.
Moduli are compared in log10, Poisson ratios linearly (undefined for mechanisms).
"""

import numpy as np

import fe_beam as FE

PROPS = ["E1", "E2", "E3", "G23", "G13", "G12", "nu23", "nu13", "nu12", "nu32", "nu31", "nu21"]
MECH_FLOOR = 1e-9  # moduli below this are treated as a mechanism
WITHIN10 = np.log10(1.1)
NU_CLIP = 10.0  # |nu| above this only occurs for (near-)mechanisms


def upper_edges(adj):
    return np.argwhere(np.triu(adj, k=1) > 0)


def knn_adj(pos, k):
    n = len(pos)
    D = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    rank = np.argsort(np.argsort(D, 1, kind="stable"), 1)
    M = rank < np.broadcast_to(np.asarray(k).reshape(-1, 1), (n, 1))
    A = (M | M.T).astype(np.uint8)
    np.fill_diagonal(A, 0)
    return A


def fe_props(job):
    """job = (frac, edges, lengths, angles) -> 12 properties in dataset order."""
    frac, edges, lengths, angles = job
    if len(edges) == 0:
        return np.r_[np.zeros(6), np.full(6, np.nan)]
    try:
        r = FE.properties(frac, edges, lengths, angles)
        out = np.r_[r["young"], r["shear"], r["poisson"]]
        if not np.all(np.isfinite(out[:6])):
            out[:6] = np.nan_to_num(out[:6], nan=0.0, posinf=0.0)
        return out
    except Exception:
        return np.r_[np.zeros(6), np.full(6, np.nan)]


def topo(pred, truth, pos):
    iu = np.triu_indices(len(truth), k=1)
    p, y = pred[iu] > 0, truth[iu] > 0
    tp = int((p & y).sum())
    fp = int(p.sum()) - tp
    fn = int(y.sum()) - tp
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    d = np.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=1)
    return {
        "f1": 2 * P * R / max(P + R, 1e-12),
        "precision": P,
        "recall": R,
        "edge_ratio": p.sum() / max(y.sum(), 1),
        "strut_length_ratio": d[p].sum() / max(d[y].sum(), 1e-12),
    }


def prop_errors(pred, ref):
    """Per-graph errors of 12 properties versus a reference vector."""
    pm = np.maximum(pred[:6], MECH_FLOOR)
    rm = np.maximum(ref[:6], MECH_FLOOR)
    log_err = np.abs(np.log10(pm / rm))
    mech = pred[:6].min() < MECH_FLOOR or ref[:6].min() < MECH_FLOOR
    # Poisson ratios are undefined for mechanisms (near-singular S): excluded
    nu_err = (
        np.full(6, np.nan)
        if mech
        else np.abs(np.clip(pred[6:], -NU_CLIP, NU_CLIP) - np.clip(ref[6:], -NU_CLIP, NU_CLIP))
    )
    return {
        "logerr_E": float(log_err[:3].mean()),
        "logerr_G": float(log_err[3:].mean()),
        "abserr_nu": float(np.nanmean(nu_err)) if np.isfinite(nu_err).any() else np.nan,
        "all_EG_within_10pct": float((log_err < WITHIN10).all()),
        "mechanism": float(pred[:6].min() < MECH_FLOOR),
    }


def r2(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30))


def r2_table(P, ref):
    """R^2 per property across graphs: log10 for moduli, linear for nu."""
    out = {}
    for k, name in enumerate(PROPS):
        if k < 6:
            out[name] = r2(
                np.log10(np.maximum(ref[:, k], MECH_FLOOR)),
                np.log10(np.maximum(P[:, k], MECH_FLOOR)),
            )
        else:
            ok = (P[:, :6].min(1) >= MECH_FLOOR) & (ref[:, :6].min(1) >= MECH_FLOOR)
            out[name] = r2(
                np.clip(ref[ok, k], -NU_CLIP, NU_CLIP), np.clip(P[ok, k], -NU_CLIP, NU_CLIP)
            )
    out["mean_EG"] = float(np.mean([out[n] for n in PROPS[:6]]))
    out["mean_nu"] = float(np.mean([out[n] for n in PROPS[6:]]))
    return out


def summarise(methods, props, labels, calibrated, topo_rows):
    res = {}
    for m in methods:
        P = props[m]
        rows = [prop_errors(P[i], props["gt"][i]) for i in range(len(P))]
        s = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        s["median_logerr_E"] = float(np.median([r["logerr_E"] for r in rows]))
        s["median_logerr_G"] = float(np.median([r["logerr_G"] for r in rows]))
        s["R2_vs_FEgt"] = r2_table(P, props["gt"])
        c = calibrated
        if c.any():
            rows_c = [prop_errors(P[i], labels[i]) for i in np.where(c)[0]]
            s["vs_labels_calibrated"] = {
                k: float(np.nanmean([r[k] for r in rows_c])) for k in rows_c[0]
            }
            s["vs_labels_calibrated"]["R2"] = r2_table(P[c], labels[c])
        if m in topo_rows and topo_rows[m]:
            t = topo_rows[m]
            s["topology"] = {k: float(np.mean([r[k] for r in t])) for k in t[0]}
        res[m] = s
    return res


def print_table(res, n, n_cal):
    print(f"\nTEST graphs: {n}   calibrated subset (FE(gt) = labels): {n_cal}")
    hdr = (
        f"{'method':<12}{'F1':>7}{'edge':>7}{'len':>7}{'logE':>8}{'logG':>8}"
        f"{'|dnu|':>8}{'EG<10%':>8}{'mech':>7}{'R2 EG':>8}{'R2 nu':>8}"
    )
    print("errors vs FE(ground truth), same solver")
    print(hdr)
    print("-" * len(hdr))
    for m, s in res.items():
        t = s.get("topology", {})
        f1 = f"{t['f1']:.3f}" if t else "  -  "
        er = f"{t['edge_ratio']:.2f}" if t else "  - "
        lr = f"{t['strut_length_ratio']:.2f}" if t else "  - "
        print(
            f"{m:<12}{f1:>7}{er:>7}{lr:>7}{s['logerr_E']:>8.3f}"
            f"{s['logerr_G']:>8.3f}{s['abserr_nu']:>8.3f}"
            f"{s['all_EG_within_10pct']:>8.3f}{s['mechanism']:>7.3f}"
            f"{s['R2_vs_FEgt']['mean_EG']:>8.3f}"
            f"{s['R2_vs_FEgt']['mean_nu']:>8.3f}"
        )
    print("\n|dnu| and R2 nu exclude mechanisms (nu undefined there).")
    print(
        "logE/logG = mean |log10(pred/ref)| (0.041 = 10 %, 0.30 = 2x);"
        " EG<10% = fraction of graphs with all six moduli within 10 %;"
        " mech = fraction with (near-)zero stiffness."
    )
