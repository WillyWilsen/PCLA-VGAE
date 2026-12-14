"""Bias, tolerance bands and paired tests of FE properties (no new FE).

Input: npz files with the FE(ground truth) target under "gt" and one [n, 12]
property array per method (fe_selection/sample_fe_properties.npz or
comparison/fe_properties.npz).
    bias        median of log10(design / target) for E and G (three directions
                pooled); < 0 means the designs are too soft; mechanisms excluded
    within      share of moduli within +-10 % and +-20 % of the target
    paired      per-graph score = mean |log10 error| of the six moduli (a
                mechanism scores 3); median, win rate, Wilcoxon signed-rank p and
                a bootstrap 95 % CI of the difference of medians

Example
    python result_stats.py --runs r=experiments/pcla_vgae_seed42/fe_selection --pairs r:mix_best50,r:transfer_best50 --out-dir experiments/pcla_vgae_seed42/stats
"""

import argparse
import json
import os
import re

import numpy as np

FLOOR = 1e-9
MECH_SCORE = 3.0
T10, T20 = np.log10(1.1), np.log10(1.2)
SKIP = {"gt", "labels", "calibrated", "graph_index"}


def signed(pred, gt):
    """Signed log10 errors of the six moduli [n, 6] and mechanism mask."""
    mech = pred[:, :6].min(1) < FLOOR
    d = np.log10(np.maximum(pred[:, :6], FLOOR)) - np.log10(np.maximum(gt[:, :6], FLOOR))
    return d, mech


def graph_score(pred, gt):
    d, mech = signed(pred, gt)
    s = np.abs(d).mean(1)
    s[mech] = MECH_SCORE
    return s


def describe(pred, gt):
    d, mech = signed(pred, gt)
    ok = ~mech
    dE, dG = d[ok, :3].ravel(), d[ok, 3:].ravel()
    return {
        "n": int(len(pred)),
        "mechanism": float(mech.mean()),
        "bias_E_factor": float(10 ** np.median(dE)),
        "bias_G_factor": float(10 ** np.median(dG)),
        "too_soft_E": float(np.mean(dE < 0)),
        "too_soft_G": float(np.mean(dG < 0)),
        "E_within10": float(np.mean(np.abs(dE) <= T10)),
        "E_within20": float(np.mean(np.abs(dE) <= T20)),
        "G_within10": float(np.mean(np.abs(dG) <= T10)),
        "G_within20": float(np.mean(np.abs(dG) <= T20)),
        "all6_within20": float(np.mean(np.all(np.abs(d) <= T20, 1) & ok)),
        "median_abs_E_factor": float(10 ** np.median(np.abs(dE))),
    }


def paired(a, b, n_boot=5000, seed=0):
    """a, b: per-graph scores (lower is better)."""
    from scipy.stats import wilcoxon

    diff = a - b
    try:
        p = float(wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
    except ValueError:
        p = float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    boot = np.median(a[idx], 1) - np.median(b[idx], 1)
    return {
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "median_diff": float(np.median(a) - np.median(b)),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "a_better": float(np.mean(a < b)),
        "b_better": float(np.mean(b < a)),
        "wilcoxon_p": p,
    }


def plot_bias(rows, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, SURF, C = "#1f1f1e", "#6b6a64", "#e4e3df", "#fcfcfb", "#2a78d6"
    names = list(rows)
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(names) + 1.4), facecolor=SURF)
    ax.set_facecolor(SURF)
    data = [rows[k] for k in names]
    kw = dict(widths=0.55, showfliers=False, patch_artist=True, whis=(10, 90))
    try:
        bp = ax.boxplot(data, orientation="horizontal", **kw)
    except TypeError:
        bp = ax.boxplot(data, vert=False, **kw)
    for b in bp["boxes"]:
        b.set(facecolor=C, alpha=0.25, edgecolor=C)
    for k in ("whiskers", "caps"):
        for x in bp[k]:
            x.set(color=C, lw=1.2)
    for m in bp["medians"]:
        m.set(color=INK, lw=2)
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(1, len(names) + 1))
    ax.set_yticklabels(names, fontsize=8.5)
    ticks = [-1, -0.5, -np.log10(2), 0, np.log10(2), 0.5, 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"×{10 ** t:.2g}" for t in ticks], fontsize=8.5)
    ax.set_xlabel(
        "E of the design / target E   (box 25–75 %, whiskers 10–90 %; "
        "left of the line = too soft)",
        color=INK,
        fontsize=9,
    )
    ax.set_title("Signed error of Young's modulus (FE)", loc="left", color=INK, fontsize=11)
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="LABEL=folder with sample_fe_properties.npz, or LABEL=file.npz",
    )
    ap.add_argument(
        "--pairs", nargs="*", default=[], help="LABEL:METHOD,LABEL:METHOD (first = a, second = b)"
    )
    ap.add_argument(
        "--plot",
        nargs="*",
        default=None,
        help="LABEL:METHOD entries for the bias plot "
        "(default: K=1 and K=50 of every run + transfer)",
    )
    ap.add_argument("--out-dir", default="stats")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    props, gt = {}, None
    for item in args.runs:
        label, path = item.split("=", 1)
        z = np.load(
            path if path.endswith(".npz") else os.path.join(path, "sample_fe_properties.npz")
        )
        if gt is None:
            gt = z["gt"]
        elif z["gt"].shape != gt.shape or not np.allclose(z["gt"], gt, equal_nan=True):
            raise ValueError(f"{label}: different test graphs / targets")
        for m in z.files:
            if m not in SKIP:
                props[f"{label}:{m}"] = z[m]

    table = {k: describe(v, gt) for k, v in props.items()}
    print(f"{len(gt)} test graphs; E/G pooled over 3 directions; " "bias = median(design / target)")
    hdr = (
        f"{'method':<34}{'bias E':>8}{'soft E':>8}{'E±10%':>8}{'E±20%':>8}"
        f"{'bias G':>8}{'G±20%':>8}{'all6±20':>8}{'mech':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k, r in table.items():
        print(
            f"{k:<34}{'×%.2f' % r['bias_E_factor']:>8}{r['too_soft_E']:>8.2f}"
            f"{r['E_within10']:>8.2f}{r['E_within20']:>8.2f}"
            f"{'×%.2f' % r['bias_G_factor']:>8}{r['G_within20']:>8.2f}"
            f"{r['all6_within20']:>8.3f}{r['mechanism']:>7.3f}"
        )

    tests = {}
    if args.pairs:
        print(
            "\nPaired comparisons (score = mean |log10 error| of the six moduli, "
            "lower is better)"
        )
        for pr in args.pairs:
            a, b = re.split(r",(?=[^,:]+:)", pr, maxsplit=1)  # labels may contain commas
            r = paired(graph_score(props[a], gt), graph_score(props[b], gt))
            tests[pr] = r
            fa, fb = 10 ** r["median_a"], 10 ** r["median_b"]
            print(
                f"  {a}  vs  {b}\n"
                f"     median ×{fa:.3f} vs ×{fb:.3f}; diff {r['median_diff']:+.4f} "
                f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (log10, 95% CI); "
                f"a better in {100 * r['a_better']:.0f}% of graphs; "
                f"Wilcoxon p = {r['wilcoxon_p']:.2g}"
            )

    sel = args.plot or [
        k for k in props if k.endswith((":model_best1", ":model_best50", ":mix_best50"))
    ]
    first = args.runs[0].split("=", 1)[0]
    for t in (f"{first}:transfer_best1", f"{first}:transfer_best50"):
        if args.plot is None and t in props:
            sel.append(t)
    sel = sel or list(props)
    rows = {}
    for k in sel:
        d, mech = signed(props[k], gt)
        rows[k] = d[~mech, :3].ravel()
    plot_bias(rows, os.path.join(args.out_dir, "bias_E.png"))

    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"n_graphs": int(len(gt)), "methods": table, "paired": tests}, f, indent=2)
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
