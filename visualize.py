"""Unit-cell figures: ground truth, prediction and error map.

Sources
    --checkpoint        PCLA-VGAE, reconstruction or generation (decoder selected
                        on validation by select_decoder.py)
    --predictions       any method in the common prediction format (baselines)
    --from-npz          saved examples

Per sample: sample_XXXXX_report.png (graph, voxel, tiling, table),
sample_XXXXX_unitcell.png (ground truth | prediction | error map),
optional voxel / supercell / interactive HTML figures, and summary.json.

Example
    python visualize.py --checkpoint experiments/pcla_vgae_seed42/best.pt --mode generation --select best median worst --report --no-unitcell
    python visualize.py --predictions experiments/byt5_cond_seed42/predictions/byt5_cond.npz --seed 42 --indices 0 1 2 --report
"""

import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

C_TP = "#1f4e79"
C_FP = "#e07b00"
C_FN = "#8c8c8c"
C_EDGE = "#2b2b2b"
C_BOX = "#9aa5b1"

NODE_TYPE_NAMES = ["corner", "edge", "face", "inner"]
NODE_TYPE_COLORS = ["#c0392b", "#27ae60", "#8e44ad", "#2c3e50"]


def undirected(a):
    a = np.asarray(a, dtype=np.uint8)
    a = np.logical_or(a, a.T).astype(np.uint8)
    np.fill_diagonal(a, 0)
    return a


def edges_from_adj(a):
    """Unique undirected edges (i < j) of a 0/1 matrix."""
    return [tuple(e) for e in np.argwhere(np.triu(a, k=1) > 0)]


def edge_sets(pred, truth):
    p = set(edges_from_adj(pred))
    t = set(edges_from_adj(truth))
    return sorted(p & t), sorted(p - t), sorted(t - p)


def strut_length(coords, adj):
    """Total strut length of a graph (same units as coords)."""
    e = np.array(edges_from_adj(adj), dtype=int).reshape(-1, 2)
    if len(e) == 0:
        return 0.0
    return float(np.linalg.norm(coords[e[:, 0]] - coords[e[:, 1]], axis=1).sum())


def metrics(pred, truth):
    tp, fp, fn = edge_sets(pred, truth)
    P = len(tp) / max(len(tp) + len(fp), 1)
    R = len(tp) / max(len(tp) + len(fn), 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    return {
        "precision": P,
        "recall": R,
        "f1": F1,
        "tp": len(tp),
        "fp": len(fp),
        "fn": len(fn),
        "edges_true": len(tp) + len(fn),
        "edges_pred": len(tp) + len(fp),
        "isolated_pred_nodes": int(np.sum(pred.sum(1) == 0)),
    }


def lattice_matrix(vector):
    """Lattice vectors as rows of a 3x3 matrix."""
    v = np.asarray(vector, dtype=float).reshape(-1)
    if v.size != 9:
        return None
    return v.reshape(3, 3)


def lattice_from_params(lengths, angles):
    """Lattice rows from (a, b, c) and (alpha, beta, gamma) in degrees."""
    a, b, c = np.asarray(lengths, dtype=float).reshape(-1)[:3]
    al, be, ga = np.radians(np.asarray(angles, dtype=float).reshape(-1)[:3])
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))
    return np.vstack([va, vb, np.array([cx, cy, cz])])


def box_segments(L, origin=np.zeros(3)):
    """12 edges of the parallelepiped spanned by rows of L."""
    a, b, c = L
    corners = {}
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                corners[(i, j, k)] = origin + i * a + j * b + k * c
    segs = []
    for (i, j, k), p in corners.items():
        for d in range(3):
            q = [i, j, k]
            if q[d] == 0:
                q[d] = 1
                segs.append((p, corners[tuple(q)]))
    return segs


def node_types(data, n):
    """Node type index 0..3 if available, else None."""
    for key in ("node_type", "node_feat"):
        if hasattr(data, key) and getattr(data, key) is not None:
            t = getattr(data, key).detach().cpu().numpy()
            if t.ndim == 2 and t.shape[1] == 4:
                return t.argmax(1)
            t = t.reshape(-1)
            if t.size == n:
                return t.astype(int)
    return None


def _draw_edges(ax, coords, edges, color, lw, ls="-", alpha=1.0):
    for i, j in edges:
        ax.plot(
            *zip(coords[i], coords[j]),
            color=color,
            lw=lw,
            ls=ls,
            alpha=alpha,
            solid_capstyle="round",
        )


def _draw_nodes(ax, coords, ntype, size=14):
    if ntype is None:
        ax.scatter(
            *coords.T,
            s=size,
            c="#2c3e50",
            depthshade=False,
            edgecolors="white",
            linewidths=0.4,
            zorder=5,
        )
        return
    for t in np.unique(ntype):
        m = ntype == t
        color = NODE_TYPE_COLORS[int(t) % len(NODE_TYPE_COLORS)]
        ax.scatter(
            *coords[m].T,
            s=size,
            c=color,
            depthshade=False,
            edgecolors="white",
            linewidths=0.4,
            zorder=5,
        )


def _style_axis(ax, pts, title, elev, azim, show_axes):
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.04 * (hi - lo).max()
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_zlim(lo[2] - pad, hi[2] + pad)
    ax.set_box_aspect(np.maximum(hi - lo, 1e-6))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=11, pad=4)
    if show_axes:
        ax.set_xlabel("x", labelpad=-8)
        ax.set_ylabel("y", labelpad=-8)
        ax.set_zlabel("z", labelpad=-8)
        ax.tick_params(labelsize=6, pad=-2)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_alpha(0.0)
            a._axinfo["grid"]["color"] = (0.9, 0.9, 0.9, 1)
    else:
        ax.set_axis_off()


def plot_unitcell(coords, truth, pred, L, ntype, info, path, elev=22, azim=-58, show_axes=False):
    tp, fp, fn = edge_sets(pred, truth)
    gt_edges = edges_from_adj(truth)
    pr_edges = edges_from_adj(pred)
    m = info["metrics"]

    pts = coords
    box = box_segments(L) if L is not None else []
    if box:
        pts = np.vstack([coords] + [np.array(s) for s in box])

    fig = plt.figure(figsize=(15, 5.6))
    panels = [
        (f"Ground truth  ({m['edges_true']} edges)", "gt"),
        (f"Prediction  ({m['edges_pred']} edges)", "pred"),
        (f"Error map  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}", "err"),
    ]
    for k, (title, kind) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        for p, q in box:
            ax.plot(*zip(p, q), color=C_BOX, lw=0.8, ls=(0, (4, 3)))
        if kind == "gt":
            _draw_edges(ax, coords, gt_edges, C_EDGE, 1.6)
        elif kind == "pred":
            _draw_edges(ax, coords, pr_edges, C_EDGE, 1.6)
        else:
            _draw_edges(ax, coords, fn, C_FN, 1.4, ls=(0, (3, 2)))
            _draw_edges(ax, coords, tp, C_TP, 1.8)
            _draw_edges(ax, coords, fp, C_FP, 1.8)
        _draw_nodes(ax, coords, ntype)
        _style_axis(ax, pts, title, elev, azim, show_axes)

    handles = [
        Line2D([], [], color=C_TP, lw=2, label="correct (TP)"),
        Line2D([], [], color=C_FP, lw=2, label="extra (FP)"),
        Line2D([], [], color=C_FN, lw=1.5, ls=(0, (3, 2)), label="missing (FN)"),
        Line2D([], [], color=C_BOX, lw=1, ls=(0, (4, 3)), label="unit cell"),
    ]
    if ntype is not None:
        for t in np.unique(ntype):
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    markersize=6,
                    markerfacecolor=NODE_TYPE_COLORS[int(t) % 4],
                    markeredgecolor="white",
                    label=f"{NODE_TYPE_NAMES[int(t) % 4]} node",
                )
            )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.suptitle(info["title"], fontsize=12, y=0.99)
    fig.text(0.5, 0.925, info["subtitle"], ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.02)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def voxel_axes(coords, L, res, radius):
    """
    Voxel-centre coordinates per axis.

    Orthogonal lattice -> grid aligned with the unit cell [0, L_dd]
    (periodic, tileable, same convention as MetamatBench / homo3D).
    Otherwise -> padded bounding box (not tileable).
    """
    if L is not None and np.allclose(L - np.diag(np.diag(L)), 0, atol=1e-6):
        ext = np.abs(np.diag(L))
        n_d = np.maximum(1, np.rint(res * ext / ext.max()).astype(int))
        axes = [(np.arange(n_d[d]) + 0.5) * ext[d] / n_d[d] for d in range(3)]
        return axes, True
    pts = coords if L is None else np.vstack([coords] + [np.array(s) for s in box_segments(L)])
    lo, hi = pts.min(0) - radius, pts.max(0) + radius
    step = (hi - lo).max() / res
    axes = [
        lo[d] + (np.arange(int(np.ceil((hi[d] - lo[d]) / step))) + 0.5) * step for d in range(3)
    ]
    return axes, False


def voxelize_axes(coords, edges, axes, radius):
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    P = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    filled = np.zeros(len(P), dtype=bool)
    for i, j in edges:
        a, b = coords[i], coords[j]
        ab = b - a
        t = np.clip((P - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        filled |= ((P - (a + t[:, None] * ab)) ** 2).sum(1) <= radius**2
    return filled.reshape(gx.shape)


def voxel_layers(coords, truth, pred, L, res, radius_frac):
    """All voxel grids needed for the figures."""
    tp, fp, fn = edge_sets(pred, truth)
    if L is not None:
        span = np.abs(L).sum(0).max()
    else:
        span = (coords.max(0) - coords.min(0)).max()
    radius = radius_frac * span
    axes, periodic = voxel_axes(coords, L, res, radius)
    vox = lambda e: voxelize_axes(coords, e, axes, radius)  # noqa: E731
    out = {
        "gt": vox(edges_from_adj(truth)),
        "pred": vox(edges_from_adj(pred)),
        "tp": vox(tp),
    }
    out["fp"] = vox(fp) & ~out["tp"]
    out["fn"] = vox(fn) & ~out["tp"] & ~out["fp"]
    out["periodic"] = periodic
    out["radius"] = radius
    return out


def draw_voxels(ax, layers, title, elev, azim, show_axes=True, axis_label="voxel"):
    shape = layers[0][0].shape
    filled = np.zeros(shape, dtype=bool)
    fc = np.zeros(shape + (4,))
    for grid, color, alpha in layers:
        fc[grid] = matplotlib.colors.to_rgba(color, alpha)
        filled |= grid
    ax.voxels(filled, facecolors=fc, edgecolor=None, shade=True)
    ax.set_xlim(0, shape[0])
    ax.set_ylim(0, shape[1])
    ax.set_zlim(0, shape[2])
    ax.set_box_aspect(shape)
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=10.5, pad=2)
    if show_axes:
        ax.set_xlabel(f"{axis_label} X", fontsize=7, labelpad=-7)
        ax.set_ylabel(f"{axis_label} Y", fontsize=7, labelpad=-7)
        ax.set_zlabel(f"{axis_label} Z", fontsize=7, labelpad=-7)
        ax.tick_params(labelsize=5.5, pad=-3)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_alpha(0.0)
            a._axinfo["grid"]["color"] = (0.88, 0.88, 0.88, 1)
    else:
        ax.set_axis_off()


def plot_voxel(
    coords, truth, pred, L, info, path, res=40, radius_frac=0.035, elev=22, azim=-58, show_axes=True
):
    """Three panels: GT voxel | Prediction voxel | Error voxel."""
    v = voxel_layers(coords, truth, pred, L, res, radius_frac)
    m = info["metrics"]
    panels = [
        (f"Ground truth  ({m['edges_true']} struts)", [(v["gt"], C_TP, 1.0)]),
        (f"Prediction  ({m['edges_pred']} struts)", [(v["pred"], C_TP, 1.0)]),
        (
            f"Error map  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}",
            [(v["tp"], C_TP, 1.0), (v["fp"], C_FP, 1.0), (v["fn"], "#bfbfbf", 0.25)],
        ),
    ]
    fig = plt.figure(figsize=(15, 5.6))
    for k, (title, layers) in enumerate(panels):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        draw_voxels(ax, layers, title, elev, azim, show_axes)
    handles = [
        Line2D([], [], color=C_TP, lw=6, label="correct strut (TP)"),
        Line2D([], [], color=C_FP, lw=6, label="extra strut (FP)"),
        Line2D([], [], color="#bfbfbf", lw=6, label="missing strut (FN)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle(info["title"], fontsize=12, y=0.99)
    fig.text(
        0.5,
        0.925,
        info["subtitle"] + f"  |  voxel grid {'×'.join(map(str, v['gt'].shape))}",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.08, wspace=0.04)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _fmt_vec(v, n=3):
    v = np.asarray(v, dtype=float).reshape(-1)
    return ", ".join(f"{x:.3g}" for x in v[:n]) + (", …" if v.size > n else "")


def _graph_panel(ax, coords, adj, L, ntype, title, elev, azim, color=C_EDGE):
    box = box_segments(L) if L is not None else []
    for p, q in box:
        ax.plot(*zip(p, q), color=C_BOX, lw=0.8, ls=(0, (4, 3)))
    _draw_edges(ax, coords, edges_from_adj(adj), color, 1.4)
    _draw_nodes(ax, coords, ntype, size=16)
    pts = np.vstack([coords] + [np.array(s) for s in box]) if box else coords
    _style_axis(ax, pts, title, elev, azim, False)


def plot_report(
    coords,
    truth,
    pred,
    L,
    ntype,
    info,
    path,
    props,
    res=40,
    radius_frac=0.035,
    n_tile=2,
    elev=22,
    azim=-58,
    pred_name="reconstruction",
):
    """
    One-page figure for a mechanical-engineering audience:

      (a) graph ground truth     (b) graph reconstruction
      (c) voxel ground truth     (d) voxel reconstruction
      (e) voxel error map        (f) GT lattice n×n×n
      (g) reconstructed lattice  (h) table
    """
    v = voxel_layers(coords, truth, pred, L, res, radius_frac)
    m = info["metrics"]
    len_gt = strut_length(coords, truth)
    len_ratio = strut_length(coords, pred) / max(len_gt, 1e-12)

    fig = plt.figure(figsize=(20, 10.4))
    gs = fig.add_gridspec(
        2, 4, left=0.005, right=0.995, top=0.9, bottom=0.075, wspace=0.02, hspace=0.1
    )

    _graph_panel(
        fig.add_subplot(gs[0, 0], projection="3d"),
        coords,
        truth,
        L,
        ntype,
        f"(a) Ground-truth graph  ({m['edges_true']} edges)",
        elev,
        azim,
    )
    _graph_panel(
        fig.add_subplot(gs[0, 1], projection="3d"),
        coords,
        pred,
        L,
        ntype,
        f"(b) {pred_name.capitalize()} graph  ({m['edges_pred']} edges)",
        elev,
        azim,
    )

    for spec, title, layers in [
        (gs[0, 2], f"(c) Ground-truth voxels  ({m['edges_true']} struts)", [(v["gt"], C_TP, 1.0)]),
        (gs[0, 3], f"(d) {pred_name.capitalize()} voxels  ({m['edges_pred']} struts)", [(v["pred"], C_TP, 1.0)]),
        (
            gs[1, 0],
            f"(e) Error map  TP={m['tp']} FP={m['fp']} " f"FN={m['fn']}",
            [(v["tp"], C_TP, 1.0), (v["fp"], C_FP, 1.0), (v["fn"], "#bfbfbf", 0.25)],
        ),
    ]:
        draw_voxels(fig.add_subplot(spec, projection="3d"), layers, title, elev, azim, True)

    if L is not None and n_tile > 1:
        span = np.abs(L).sum(0).max()
        radius = radius_frac * span
        res_t = int(round(res * 1.5))
        nt = f"{n_tile}×{n_tile}×{n_tile}"
        for spec, adj, title in [
            (gs[1, 1], truth, f"(f) Ground-truth lattice  ({nt} cells)"),
            (gs[1, 2], pred, f"(g) {pred_name.capitalize()} lattice  ({nt} cells)"),
        ]:
            tc, te = tile(coords, adj, L, n_tile)
            axes_t, _ = voxel_axes(tc, None, res_t, radius)
            grid = voxelize_axes(tc, te, axes_t, radius)
            draw_voxels(
                fig.add_subplot(spec, projection="3d"),
                [(grid, C_TP, 1.0)],
                title,
                elev,
                azim,
                False,
            )

    ax = fig.add_subplot(gs[1, 3])
    ax.set_axis_off()
    pois = np.asarray(props["poisson"], dtype=float).reshape(-1)
    rows = [
        ("Ground-truth properties (dataset labels, model input)", None),
        ("E/Es  (x, y, z)", _fmt_vec(props["young"])),
        ("G/Es", _fmt_vec(props["shear"])),
        (
            "Poisson's ratio  ν",
            _fmt_vec(pois[:3]) + ("\n" + _fmt_vec(pois[3:6]) if pois.size > 3 else ""),
        ),
        ("Lattice geometry", None),
        (
            "a, b, c  |  α, β, γ (°)",
            f"{_fmt_vec(props['lengths'])}  |  {_fmt_vec(props['angles'])}",
        ),
        (f"{pred_name.capitalize()} quality", None),
        (
            f"Nodes  |  true struts / {pred_name}",
            f"{len(coords)}  |  {m['edges_true']} / {m['edges_pred']}",
        ),
        ("TP / FP / FN", f"{m['tp']} / {m['fp']} / {m['fn']}"),
        ("Precision / Recall / F1", f"{m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f}"),
        (
            f"Total strut length  {pred_name} / true",
            f"{len_ratio:.3f}  (≈ relative density ratio)",
        ),
    ]
    y = 1.0
    for label, value in rows:
        if value is None:
            y -= 0.012
            ax.text(
                0.03,
                y,
                label,
                fontsize=10,
                fontweight="bold",
                color="#1f2d3d",
                transform=ax.transAxes,
                va="top",
            )
            y -= 0.062
            continue
        ax.text(0.05, y, label, fontsize=8.3, color="#555555", transform=ax.transAxes, va="top")
        y -= 0.042
        ax.text(
            0.05,
            y,
            value,
            fontsize=9,
            color="#111111",
            family="monospace",
            transform=ax.transAxes,
            va="top",
            linespacing=1.3,
        )
        y -= 0.05 + 0.04 * value.count("\n")
    fig.text(
        0.995,
        0.006,
        "Property labels: Euler-Bernoulli beam homogenisation, ρ = 0.01, "
        "Es = 1 MPa, νs = 0.3 (Lumpe & Stankovic, 2021).\n"
        f"Voxels {'×'.join(map(str, v['gt'].shape))}: strut radius "
        f"{radius_frac:.3f} × cell size, for display only.",
        fontsize=7.5,
        color="#777777",
        ha="right",
        va="bottom",
        linespacing=1.4,
    )

    handles = [
        Line2D([], [], color=C_TP, lw=6, label="correct strut (TP)"),
        Line2D([], [], color=C_FP, lw=6, label="extra strut (FP)"),
        Line2D([], [], color="#bfbfbf", lw=6, label="missing strut (FN)"),
    ]
    if ntype is not None:
        handles += [
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markersize=7,
                markerfacecolor=NODE_TYPE_COLORS[int(t) % 4],
                markeredgecolor="white",
                label=f"{NODE_TYPE_NAMES[int(t) % 4]} node",
            )
            for t in np.unique(ntype)
        ]
    fig.legend(
        handles=handles,
        loc="lower left",
        ncol=len(handles),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.003, 0.0),
    )
    fig.suptitle(info["title"], fontsize=13, x=0.006, ha="left", y=0.985)
    fig.text(0.006, 0.94, info["subtitle"], fontsize=9, color="#555555")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def tile(coords, adj, L, n):
    """Repeat a unit cell n x n x n times along the lattice vectors."""
    N = len(coords)
    edges = edges_from_adj(adj)
    all_c, all_e = [], []
    k = 0
    for i in range(n):
        for j in range(n):
            for l in range(n):
                shift = i * L[0] + j * L[1] + l * L[2]
                all_c.append(coords + shift)
                all_e += [(a + k * N, b + k * N) for a, b in edges]
                k += 1
    return np.vstack(all_c), all_e


def plot_supercell(coords, truth, pred, L, n, info, path, elev=22, azim=-58):
    fig = plt.figure(figsize=(11, 5.6))
    for k, (adj, title) in enumerate([(truth, "Ground truth"), (pred, "Prediction")]):
        c, e = tile(coords, adj, L, n)
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        _draw_edges(ax, c, e, C_EDGE if k == 0 else C_TP, 1.0)
        ax.scatter(*c.T, s=4, c="#2c3e50", depthshade=False)
        _style_axis(ax, c, f"{title}  ({n}×{n}×{n} cells)", elev, azim, False)
    fig.suptitle(info["title"] + "  — periodic lattice", fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.02)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_html(coords, truth, pred, L, ntype, info, path):
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  plotly not installed, skipping HTML " "(pip install plotly)")
        return

    tp, fp, fn = edge_sets(pred, truth)

    def line_trace(edges, color, name, dash="solid", width=5):
        xs, ys, zs = [], [], []
        for i, j in edges:
            for v in (coords[i], coords[j]):
                xs.append(v[0])
                ys.append(v[1])
                zs.append(v[2])
            xs.append(None)
            ys.append(None)
            zs.append(None)
        return go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            name=name,
            line=dict(color=color, width=width, dash=dash),
        )

    traces = []
    if L is not None:
        xs, ys, zs = [], [], []
        for p, q in box_segments(L):
            xs += [p[0], q[0], None]
            ys += [p[1], q[1], None]
            zs += [p[2], q[2], None]
        traces.append(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                name="unit cell",
                line=dict(color=C_BOX, width=2, dash="dash"),
            )
        )
    traces += [
        line_trace(tp, C_TP, f"correct (TP={len(tp)})"),
        line_trace(fp, C_FP, f"extra (FP={len(fp)})"),
        line_trace(fn, C_FN, f"missing (FN={len(fn)})", dash="dash", width=4),
    ]
    colors = "#2c3e50" if ntype is None else [NODE_TYPE_COLORS[int(t) % 4] for t in ntype]
    traces.append(
        go.Scatter3d(
            x=coords[:, 0],
            y=coords[:, 1],
            z=coords[:, 2],
            mode="markers",
            name="nodes",
            marker=dict(size=4, color=colors),
            text=[f"node {i}" for i in range(len(coords))],
            hoverinfo="text",
        )
    )

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"{info['title']}<br><sup>{info['subtitle']}</sup>",
        scene=dict(aspectmode="data"),
        width=1000,
        height=800,
        legend=dict(itemsizing="constant"),
    )
    fig.write_html(path, include_plotlyjs="cdn")


MODE_LABEL = {"reconstruction": "reconstruction", "generation": "generation"}


def describe(n_nodes, label, m, props, threshold, decoder):
    thr_used = decoder.startswith("threshold")
    title = (
        f"{label}  |  N={n_nodes} nodes  |  "
        f"P={m['precision']:.3f}  R={m['recall']:.3f}  "
        f"F1={m['f1']:.3f}"
    )
    subtitle = (
        f"E=[{_fmt_vec(props['young'])}]  "
        f"G=[{_fmt_vec(props['shear'])}]  "
        f"ν=[{_fmt_vec(props['poisson'])}]  |  decoder={decoder}"
        + (f", threshold={threshold:.3f}" if thr_used and threshold is not None else "")
    )
    return {"title": title, "subtitle": subtitle, "metrics": m}


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def sample_from_data(data, pred, truth, coords_mode):
    if coords_mode == "frac" and hasattr(data, "frac_coords"):
        coords, L = _np(data.frac_coords).astype(float), np.eye(3)
    else:
        coords = _np(data.cart_coords).astype(float)
        L = lattice_matrix(_np(data.vector))
        if L is None:
            L = lattice_from_params(_np(data.lengths), _np(data.angles))
    props = {k: _np(getattr(data, k)) for k in ("young", "shear", "poisson", "lengths", "angles")}
    return coords, L, node_types(data, len(coords)), props


def load_npz(path):
    """Saved qualitative examples (two formats used in the experiments)."""
    d = np.load(path, allow_pickle=False)
    k = set(d.files)
    coords = (d["cart_coords"] if "cart_coords" in k else d["coords"]).astype(float)
    t = d["adj_true"] if "adj_true" in k else d["gt_adjacency"]
    p = d["adj_pred"] if "adj_pred" in k else d["pred_adjacency"]
    truth, pred = undirected(t > 0), undirected(p > 0)
    if "lengths" in k and "angles" in k:
        L = lattice_from_params(d["lengths"], d["angles"])
    else:
        L = np.diag(np.maximum(coords.max(0), 1e-6))
    nan = np.array([np.nan])
    props = {
        key: (d[key] if key in k else nan)
        for key in ("young", "shear", "poisson", "lengths", "angles")
    }
    thr = float(d["threshold"]) if "threshold" in k else None
    return coords, truth, pred, L, props, thr


def decoder_name(settings):
    return f"{settings['variant']} / {settings['decoder']}"


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="PCLA-VGAE best.pt")
    src.add_argument("--predictions", help="prediction file of any method (predictions.py)")
    src.add_argument("--from-npz", nargs="+", help="render saved .npz examples")
    ap.add_argument("--seed", type=int, default=42, help="split seed for --predictions")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--indices", type=int, nargs="*", default=None)
    ap.add_argument(
        "--select",
        nargs="*",
        default=None,
        choices=["best", "median", "worst"],
        help="pick samples by F1 after scanning the split",
    )
    ap.add_argument("--scan-limit", type=int, default=1000)
    ap.add_argument("--mode", default="generation", choices=["reconstruction", "generation"])
    ap.add_argument(
        "--raw-decoder", action="store_true", help="decoder selected without periodic tying"
    )
    ap.add_argument("--coords", default="cart", choices=["cart", "frac"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--voxel", action="store_true")
    ap.add_argument("--no-unitcell", action="store_true")
    ap.add_argument("--voxel-res", type=int, default=40)
    ap.add_argument(
        "--strut-radius",
        type=float,
        default=0.035,
        help="strut radius as a fraction of the cell size",
    )
    ap.add_argument("--tile", type=int, default=2)
    ap.add_argument("--supercell", type=int, default=0)
    ap.add_argument("--html", action="store_true")
    ap.add_argument("--show-axes", action="store_true")
    ap.add_argument("--elev", type=float, default=22)
    ap.add_argument("--azim", type=float, default=-58)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    samples, decoder = [], "saved"
    if args.from_npz:
        out_dir = args.output_dir or "unitcell_npz"
        for p in args.from_npz:
            coords, truth, pred, L, props, thr = load_npz(p)
            name = os.path.splitext(os.path.basename(p))[0]
            samples.append((name, name, coords, truth, pred, L, None, props, thr))
    elif args.predictions:
        from data import build_dataloaders
        from inference import true_adjacency
        from predictions import load_predictions, to_adjacency

        graphs, meta = load_predictions(args.predictions)
        decoder = meta.get("method", "predictions")
        test = build_dataloaders(seed=args.seed)[2].dataset
        out_dir = args.output_dir or os.path.splitext(args.predictions)[0] + "_figures"
        ranked = sorted(graphs)
        chosen = list(args.indices or [])
        if args.select:
            ranked = ranked[: args.scan_limit]
            f1 = [metrics(to_adjacency(*graphs[g]), true_adjacency(test[g]))["f1"] for g in ranked]
            order = np.argsort(f1)
            pick = {"worst": order[0], "median": order[len(order) // 2], "best": order[-1]}
            chosen += [ranked[pick[s]] for s in args.select]
        for idx in dict.fromkeys(chosen or ranked[:3]):
            data = test[idx]
            truth, pred = true_adjacency(data), to_adjacency(*graphs[idx])
            coords, L, ntype, props = sample_from_data(data, pred, truth, args.coords)
            samples.append(
                (
                    f"sample_{idx:05d}",
                    f"test sample #{idx} · {decoder}",
                    coords,
                    truth,
                    pred,
                    L,
                    ntype,
                    props,
                    None,
                )
            )
    else:
        import torch

        from data import build_dataloaders
        from inference import decoder_settings, load_model, predict

        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model, ckpt = load_model(args.checkpoint, device)
        cfg = ckpt["config"]
        settings = decoder_settings(args.checkpoint, args.mode, raw=args.raw_decoder)
        decoder = decoder_name(settings)
        print(f"mode {args.mode} | decoder {settings}")
        loaders = dict(
            zip(
                ["train", "valid", "test"],
                build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"]),
            )
        )
        dataset = loaders[args.split].dataset
        out_dir = args.output_dir or os.path.join(
            os.path.dirname(args.checkpoint), f"unitcell_{args.split}_{args.mode}"
        )
        chosen = list(args.indices or [])
        if args.select:
            n_scan = min(args.scan_limit, len(dataset))
            print(f"scanning {n_scan} {args.split} graphs to rank by F1 ...")
            scores = [
                metrics(*predict(model, dataset[i], device, settings, args.mode)[:2])["f1"]
                for i in range(n_scan)
            ]
            order = np.argsort(scores)
            pick = {
                "worst": int(order[0]),
                "median": int(order[len(order) // 2]),
                "best": int(order[-1]),
            }
            print(f"  F1 mean {np.mean(scores):.4f}, median {np.median(scores):.4f}")
            for s in args.select:
                print(f"  {s:<6}: index {pick[s]}  F1 {scores[pick[s]]:.4f}")
                chosen.append(pick[s])
        for idx in dict.fromkeys(chosen or [0, 1, 2]):
            data = dataset[idx]
            pred, truth, _ = predict(model, data, device, settings, args.mode)
            coords, L, ntype, props = sample_from_data(data, pred, truth, args.coords)
            samples.append(
                (
                    f"sample_{idx:05d}",
                    f"{args.split} sample #{idx} · {MODE_LABEL[args.mode]}",
                    coords,
                    truth,
                    pred,
                    L,
                    ntype,
                    props,
                    settings.get("threshold"),
                )
            )

    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for name, label, coords, truth, pred, L, ntype, props, thr in samples:
        m = metrics(pred, truth)
        info = describe(len(coords), label, m, props, thr, decoder)
        stem = os.path.join(out_dir, name)
        if not args.no_unitcell:
            plot_unitcell(
                coords,
                truth,
                pred,
                L,
                ntype,
                info,
                stem + "_unitcell.png",
                args.elev,
                args.azim,
                args.show_axes,
            )
        if args.voxel:
            plot_voxel(
                coords,
                truth,
                pred,
                L,
                info,
                stem + "_voxel.png",
                args.voxel_res,
                args.strut_radius,
                args.elev,
                args.azim,
            )
        if args.report:
            plot_report(
                coords,
                truth,
                pred,
                L,
                ntype,
                info,
                stem + "_report.png",
                props,
                args.voxel_res,
                args.strut_radius,
                args.tile,
                args.elev,
                args.azim,
                MODE_LABEL.get(args.mode, "reconstruction"),
            )
        if args.supercell > 1 and L is not None:
            plot_supercell(
                coords,
                truth,
                pred,
                L,
                args.supercell,
                info,
                stem + "_supercell.png",
                args.elev,
                args.azim,
            )
        if args.html:
            save_html(coords, truth, pred, L, ntype, info, stem + "_interactive.html")
        summary.append({"sample": name, **m})
        print(f"saved {stem}_*  F1 {m['f1']:.4f}")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": args.checkpoint or args.predictions or args.from_npz,
                "mode": args.mode,
                "decoder": decoder,
                "samples": summary,
            },
            f,
            indent=2,
        )
    print(f"output folder: {out_dir}")


if __name__ == "__main__":
    main()
