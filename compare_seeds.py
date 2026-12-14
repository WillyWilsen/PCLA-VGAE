"""Mean +- standard deviation over seeds of several comparison tables
(evaluate_predictions.py output, one per seed, same method labels).

Example
    python compare_seeds.py --tables experiments/results/comparison/seed42/comparison.json experiments/results/comparison/seed43/comparison.json experiments/results/comparison/seed44/comparison.json --out experiments/results/comparison/3seeds
"""

import argparse
import json
import os

import numpy as np

KEYS = [("f1", "F1", 3), ("precision", "Prec.", 3), ("link_accuracy", "Link acc.", 3), ("edge_ratio", "Strut ratio", 2),
        ("Conn_p", "Conn_p", 3), ("DR_p", "DR_p", 3), ("median_E_error_factor", "Error E", 2), ("R2_EG", "R2 (E,G)", 2),
        ("E_within20", "E +-20%", 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="+", required=True)
    ap.add_argument("--out", default="experiments/results/comparison/3seeds")
    args = ap.parse_args()
    tabs = [json.load(open(t, encoding="utf-8")) for t in args.tables]
    labels = [m for m in tabs[0]["methods"] if all(m in t["methods"] for t in tabs)]
    missing = sorted({m for t in tabs for m in t["methods"]} - set(labels))
    if missing:
        print("only in some tables (left out):", missing)
    res, rows = {}, []
    for m in labels:
        res[m] = {}
        cells = [m]
        for k, _, dp in KEYS:
            v = np.array([t["methods"][m].get(k, np.nan) for t in tabs], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                res[m][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
                cells.append(f"{v.mean():.{dp}f} ± {res[m][k]['std']:.{dp}f}")
            else:
                cells.append("-")
        rows.append(cells)
    md = [f"Seeds: {[t['seed'] for t in tabs]}; mean ± std over seeds", "",
          "| Method | " + " | ".join(h for _, h, _ in KEYS) + " |", "|" + "---|" * (len(KEYS) + 1)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    os.makedirs(args.out, exist_ok=True)
    json.dump({"seeds": [t["seed"] for t in tabs], "methods": res}, open(os.path.join(args.out, "comparison.json"), "w"), indent=2)
    with open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
