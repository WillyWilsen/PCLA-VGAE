"""Equivalence test (TOST) between two generators on the same test graphs.

significance.py asks "are A and B different?". A non-significant or tiny
difference does not show that they are equivalent; this script tests that
directly. Per graph the score is the log10 error of E (mean over E1-E3) or G
(mean over G23, G13, G12) against FE(ground truth), exactly as in
significance.py, and d = score_A - score_B (negative = A better).

For an equivalence margin delta (in log10 units; log10(1.05) = 0.0212 means
"the error factors differ by less than 5 %") two one-sided tests are run:
    H0_low : mean(d) <= -delta   vs  mean(d) > -delta
    H0_high: mean(d) >= +delta   vs  mean(d) < +delta
Equivalence is accepted when both are rejected, i.e. p_TOST = max(p_low,
p_high) < alpha. Equivalently, the (1 - 2 alpha) confidence interval of mean(d)
lies inside (-delta, +delta). Reported for the paired t-test and for the
Wilcoxon signed-rank test (shifted by +-delta, location = pseudo-median), per
seed and pooled over the seeds (pooled pairs are treated as independent; the
per-seed rows show that the result does not depend on that).

Example (PowerShell, pcla_vgae folder)
    python equivalence.py --seeds 42 43 44 --margins 0.0212 0.0414 `
      --a "PCLA-VGAE gen=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_best1" `
          "PCLA-VGAE best-50=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_best50" `
          "PCLA-VGAE hybrid 200=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" `
      --b "diffusion gen=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_best1" `
          "diffusion best-50=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_best50" `
          "diffusion hybrid 200=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" `
      --out experiments/results/equivalence
"""

import argparse
import json
import os

import numpy as np
from scipy import stats

from significance import parse, per_graph


def tost_t(d, delta):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    p_low = stats.t.sf((m + delta) / se, n - 1)  # H0: mean <= -delta
    p_high = stats.t.cdf((m - delta) / se, n - 1)  # H0: mean >= +delta
    return float(max(p_low, p_high))


def tost_wilcoxon(d, delta):
    p_low = stats.wilcoxon(d + delta, alternative="greater").pvalue
    p_high = stats.wilcoxon(d - delta, alternative="less").pvalue
    return float(max(p_low, p_high))


def ci_mean(d, level):
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return [float(m - h), float(m + h)]


def describe(d, margins, alpha):
    d = d[np.isfinite(d)]
    out = {
        "n": int(len(d)),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci90_mean": ci_mean(d, 1 - 2 * alpha),
        "margins": {},
    }
    for delta in margins:
        pt, pw = tost_t(d, delta), tost_wilcoxon(d, delta)
        out["margins"][f"{delta:.4f}"] = {
            "factor_pct": float(100 * (10**delta - 1)),
            "p_tost_t": pt,
            "p_tost_wilcoxon": pw,
            "equivalent_t": bool(pt < alpha),
            "equivalent_wilcoxon": bool(pw < alpha),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--a", nargs="+", required=True, help="name=path_template:key per comparison")
    ap.add_argument("--b", nargs="+", required=True, help="same order as --a")
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0212, 0.0414],
                    help="equivalence margins in log10 units (0.0212 = 5 %%, 0.0414 = 10 %%)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default="experiments/results/equivalence")
    args = ap.parse_args()
    assert len(args.a) == len(args.b), "--a and --b need the same number of entries"
    os.makedirs(args.out, exist_ok=True)

    res = []
    head = "| A | B | metric | seeds | n | mean diff (A-B) | 90% CI |"
    sep = "|---|---|---|---|---|---|---|"
    for delta in args.margins:
        head += f" TOST p (t / Wilcoxon), ±{100 * (10**delta - 1):.0f}% |"
        sep += "---|"
    lines = [head, sep]
    for sa, sb in zip(args.a, args.b):
        (na, pa, ka), (nb, pb, kb) = parse(sa), parse(sb)
        dE_all, dG_all, per_seed = [], [], {}
        for s in args.seeds:
            za, zb = np.load(pa.format(s=s)), np.load(pb.format(s=s))
            gt = za["gt"]
            if "gt" in zb.files and not np.allclose(zb["gt"], gt, equal_nan=True):
                raise SystemExit(f"seed {s}: different ground-truth FE in the two files (different graphs)")
            eA, gA = per_graph(za[ka], gt)
            eB, gB = per_graph(zb[kb], gt)
            per_seed[s] = {"E": describe(eA - eB, args.margins, args.alpha),
                           "G": describe(gA - gB, args.margins, args.alpha)}
            dE_all.append(eA - eB)
            dG_all.append(gA - gB)
        pooled = {"E": describe(np.concatenate(dE_all), args.margins, args.alpha),
                  "G": describe(np.concatenate(dG_all), args.margins, args.alpha)}
        res.append({"A": na, "B": nb, "per_seed": per_seed, "pooled": pooled})
        for m in ("E", "G"):
            for tag, r in [(str(s), per_seed[s][m]) for s in args.seeds] + [("pooled", pooled[m])]:
                row = (f"| {na} | {nb} | log err {m} | {tag} | {r['n']} | {r['mean_diff']:+.4f} | "
                       f"[{r['ci90_mean'][0]:+.4f}, {r['ci90_mean'][1]:+.4f}] |")
                for delta in args.margins:
                    t = r["margins"][f"{delta:.4f}"]
                    row += f" {t['p_tost_t']:.2g} / {t['p_tost_wilcoxon']:.2g} |"
                lines.append(row)
    lines += ["", f"Equivalent at margin delta when TOST p < {args.alpha}; negative mean diff = A has the smaller error."]
    with open(os.path.join(args.out, "equivalence.json"), "w", encoding="utf-8") as f:
        json.dump({"alpha": args.alpha, "margins_log10": args.margins, "results": res}, f, indent=2)
    with open(os.path.join(args.out, "equivalence.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
