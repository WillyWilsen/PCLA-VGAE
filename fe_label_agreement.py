"""How well the beam-FE implementation (fe_beam.py) reproduces the dataset labels.

Every design in the thesis is scored against FE(ground truth), i.e. the
dataset structure re-simulated with fe_beam.py, not against the stored labels,
so that design and target are measured with the same solver. This script
reports how close FE(ground truth) is to the MetaModulus labels (Lumpe &
Stankovic 2021), per property and pooled over the seeds:
    moduli (E1-E3, G23, G13, G12): R2 of log10 values, median |log10 ratio| as a
        factor, share within 1 % and 5 %
    Poisson ratios (6): R2 and median absolute difference
    calibrated: share of graphs whose six moduli are all within 1.2 % (the mask
        used by fe_selection.py)
Mechanisms (a modulus below 1e-9 in either array) are excluded.

Input: sample_fe_properties.npz (or reference_fe.npz) of fe_selection.py, which
hold 'gt' (FE of the dataset structure) and 'labels'.

Example (PowerShell, pcla_vgae folder)
    python fe_label_agreement.py --runs experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz `
        --seeds 42 43 44 --out experiments/results/fe_label_agreement
"""

import argparse
import json
import os

import numpy as np

NAMES = ["E1", "E2", "E3", "G23", "G13", "G12", "nu23", "nu13", "nu12", "nu32", "nu31", "nu21"]
FLOOR = 1e-9


def r2(y, p):
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def agreement(gt, lab, cal=None):
    ok = (gt[:, :6].min(1) >= FLOOR) & (lab[:, :6].min(1) >= FLOOR) & np.isfinite(gt).all(1) & np.isfinite(lab).all(1)
    g, l = gt[ok], lab[ok]
    out = {"n": int(ok.sum()), "excluded": int((~ok).sum()), "properties": {}}
    lg, ll = np.log10(g[:, :6]), np.log10(l[:, :6])
    for k in range(6):
        d = np.abs(lg[:, k] - ll[:, k])
        out["properties"][NAMES[k]] = {
            "r2_log": r2(ll[:, k], lg[:, k]),
            "median_factor": float(10 ** np.median(d)),
            "within1pct": float(np.mean(d <= np.log10(1.01))),
            "within5pct": float(np.mean(d <= np.log10(1.05))),
        }
    for k in range(6, 12):
        out["properties"][NAMES[k]] = {
            "r2": r2(l[:, k], g[:, k]),
            "median_abs_diff": float(np.median(np.abs(g[:, k] - l[:, k]))),
        }
    d6 = np.abs(lg - ll)
    out["moduli_all_within1.2pct"] = float(np.mean((d6 <= np.log10(1.012)).all(1)))
    out["moduli_median_factor"] = float(10 ** np.median(d6))
    if cal is not None:
        out["calibrated_mask_share"] = float(np.mean(cal))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="path template with {s} for the seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", default="experiments/results/fe_label_agreement")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    G, L, C, per_seed = [], [], [], {}
    for s in args.seeds:
        z = np.load(args.runs.format(s=s))
        gt, lab = z["gt"], z["labels"]
        cal = z["calibrated"] if "calibrated" in z.files else None
        per_seed[s] = agreement(gt, lab, cal)
        G.append(gt)
        L.append(lab)
        if cal is not None:
            C.append(cal)
    pooled = agreement(np.concatenate(G), np.concatenate(L), np.concatenate(C) if C else None)
    res = {"per_seed": per_seed, "pooled": pooled}
    lines = [f"FE(ground truth) with fe_beam.py vs MetaModulus labels, {pooled['n']} test graphs "
             f"(seeds {', '.join(map(str, args.seeds))}; {pooled['excluded']} mechanisms excluded)", "",
             "| Property | R2 (log) | median factor | within 1% | within 5% |", "|---|---|---|---|---|"]
    for k in NAMES[:6]:
        p = pooled["properties"][k]
        lines.append(f"| {k} | {p['r2_log']:.4f} | ×{p['median_factor']:.4f} | {p['within1pct']:.3f} | {p['within5pct']:.3f} |")
    lines += ["", "| Poisson ratio | R2 | median abs diff |", "|---|---|---|"]
    for k in NAMES[6:]:
        p = pooled["properties"][k]
        lines.append(f"| {k} | {p['r2']:.4f} | {p['median_abs_diff']:.4f} |")
    lines += ["", f"All six moduli within 1.2 %: {pooled['moduli_all_within1.2pct']:.3f}; "
                  f"median factor over the six moduli ×{pooled['moduli_median_factor']:.4f}"]
    with open(os.path.join(args.out, "fe_label_agreement.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(args.out, "fe_label_agreement.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
