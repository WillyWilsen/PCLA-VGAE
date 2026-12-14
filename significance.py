"""Paired significance test between two methods on the same test graphs.

Per graph: log10 error of E (mean over E1-E3) and of G (mean over G23, G13, G12)
against FE(ground truth), as in fe_metrics.prop_errors. Pairs are pooled over the
seeds (each seed has its own test graphs and runs). Reported per comparison:
mean and median difference (A - B; negative = A better), 95 % bootstrap CI of
the mean difference, share of graphs where A is better, Wilcoxon signed-rank
p-value (two-sided), per seed and pooled.

Each method is given as  name=path_template:key  where {s} in the path is the seed
and key is the array name in the .npz (sample_fe_properties.npz of fe_selection.py
or fe_properties.npz of evaluate_predictions.py; both hold 'gt').

Example (PowerShell)
    python significance.py --seeds 42 43 44 `
      --a "PCLA-VGAE hybrid 200=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" `
      --b "diffusion hybrid 200=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" `
      --out experiments/results/significance
"""

import argparse
import json
import os

import numpy as np

from fe_metrics import prop_errors


def parse(spec):
    name, rest = spec.split("=", 1)
    path, key = rest.rsplit(":", 1)
    return name, path, key


def per_graph(P, gt):
    e = [prop_errors(P[i], gt[i]) for i in range(len(gt))]
    return np.array([x["logerr_E"] for x in e]), np.array([x["logerr_G"] for x in e])


def wilcoxon_p(d):
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) < 10:
        return float("nan")
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(d).pvalue)
    except ImportError:  # normal approximation
        from math import erf, sqrt

        r = np.argsort(np.argsort(np.abs(d))) + 1.0
        w = r[d > 0].sum()
        n = len(d)
        mu, sd = n * (n + 1) / 4, np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (w - mu) / sd
        return float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))))


def summary(d, rng, B=5000):
    d = d[np.isfinite(d)]
    boot = np.array([rng.choice(d, len(d)).mean() for _ in range(B)])
    return {
        "n": int(len(d)),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "share_A_better": float((d < 0).mean()),
        "share_tie": float((d == 0).mean()),
        "wilcoxon_p": wilcoxon_p(d),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--a", nargs="+", required=True, help="method A per comparison")
    ap.add_argument("--b", nargs="+", required=True, help="method B per comparison (same order)")
    ap.add_argument("--out", default="experiments/results/significance")
    args = ap.parse_args()
    assert len(args.a) == len(args.b), "--a and --b need the same number of entries"
    rng = np.random.default_rng(0)
    os.makedirs(args.out, exist_ok=True)
    res, lines = [], ["| A | B | metric | seeds | n | mean diff (A-B) | 95% CI | A better | Wilcoxon p |",
                      "|---|---|---|---|---|---|---|---|---|"]
    for sa, sb in zip(args.a, args.b):
        (na, pa, ka), (nb, pb, kb) = parse(sa), parse(sb)
        dE_all, dG_all, per_seed = [], [], {}
        for s in args.seeds:
            za, zb = np.load(pa.format(s=s)), np.load(pb.format(s=s))
            gt = za["gt"]
            if "gt" in zb.files and not np.allclose(zb["gt"], gt, equal_nan=True):
                raise SystemExit(f"seed {s}: the two files have different ground-truth FE (different graphs)")
            eA, gA = per_graph(za[ka], gt)
            eB, gB = per_graph(zb[kb], gt)
            dE, dG = eA - eB, gA - gB
            per_seed[s] = {"E": summary(dE, rng, 1000), "G": summary(dG, rng, 1000)}
            dE_all.append(dE)
            dG_all.append(dG)
        pooled = {"E": summary(np.concatenate(dE_all), rng), "G": summary(np.concatenate(dG_all), rng)}
        res.append({"A": na, "B": nb, "per_seed": per_seed, "pooled": pooled})
        for m in ("E", "G"):
            for tag, r in [(str(s), per_seed[s][m]) for s in args.seeds] + [("pooled", pooled[m])]:
                lines.append(f"| {na} | {nb} | log err {m} | {tag} | {r['n']} | {r['mean_diff']:+.4f} | "
                             f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['share_A_better']:.2f} | {r['wilcoxon_p']:.2g} |")
    with open(os.path.join(args.out, "significance.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(args.out, "significance.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
