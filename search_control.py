"""Controllability of generator + FE search, as a function of the FE budget.

For each seed and generator, the first --limit test graphs keep their nodes and
lattice and the target (FE of the ground truth) is scaled by f (--mode iso | z).
Candidates for target f: the generator's structure for condition f plus K-1 strut
budgets of the same probabilities (as fe_selection.py). Budgets reported:
    1     the generator alone (no FE)
    K     best of the K candidates by the FE objective (K FE evaluations)
    T...  FE-guided edge flips from that best candidate up to T evaluations in total
For every budget: median slope of the FE response over log10 f (ideal 1), share of
graphs with a positive slope, Spearman, and median log10 error of E to the scaled
target, per seed and pooled.

Example (PowerShell, Thesis folder)
    python search_control.py --seeds 42 43 44 --limit 60 --workers 6 `
        --pcla "PCLA-VGAE=experiments/pcla_vgae_seed{s}/best.pt" `
        --diffusion "Edge diffusion=experiments/ediff50_seed{s}/best.pt" `
        --out experiments/results/controllability/fe_search_3seeds
"""

import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from controllability import response, scaled, spearman
from data import build_dataloaders
from decoding import decode_matrix
from fe_metrics import MECH_FLOOR, fe_props, prop_errors, upper_edges
from fe_search import objective, refine_one
from fe_selection import density_alphas
from guided_control import scale_target
from inference import decoder_settings, edge_probabilities, true_adjacency
from model import load_checkpoint


def search_job(job):
    """-> (len(budgets), 12) FE properties after each budget."""
    frac, L, An, target, cands, prob, budgets, n_cand = job
    out, P, J = [], [], []
    for A in cands:
        p = fe_props((frac, upper_edges(A), L, An))
        P.append(p)
        J.append(objective(p, target))
    K = len(cands)
    i = int(np.argmin(J))
    cur_adj, cur_p, used = cands[i], P[i], K
    for b in budgets:
        if b == 1:
            out.append(P[0])
        elif b <= K:
            out.append(P[int(np.argmin(J[:b]))])
        else:
            steps = b - used + 1
            if steps > 1:
                r = refine_one((frac, L, An, cur_adj, prob, target, steps, n_cand))
                cur_adj, cur_p, used = r["adj"], r["p_end"], b
            out.append(cur_p)
    return np.array(out)


def load_diffusion():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("edge_diffusion", os.path.join(here, "baselines", "edge_diffusion.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)
    return ed


def pcla_generator(path, device, mode):
    model, ck = load_checkpoint(path, device)
    model.eval()
    st = decoder_settings(path, "generation")

    def gen(d, f):
        prob, deg = edge_probabilities(model, d, device, "generation", condition=scaled(d.to(device), f, mode))
        return prob, deg, st["alpha"], st

    return gen, ck["config"]


def diffusion_generator(ed, path, device, mode):
    model, cfg = ed.load(path, device)
    summ = os.path.join(os.path.dirname(os.path.abspath(path)), "predictions", "edge_diffusion_summary_k1.json")
    alpha = json.load(open(summ, encoding="utf-8"))["alpha"]
    st = {"variant": "tie_mean", "decoder": "budget+dangle+repair", "threshold": None, "alpha": alpha}

    def gen(d, f):
        b = d.clone().to(device)
        b.young, b.shear, b.poisson = scaled(b, f, mode)
        g = torch.Generator(device=device).manual_seed(12345 + int(d.num_nodes))
        _, p0 = model.sample(b, g, 1)
        p0 = p0.cpu().numpy().astype(np.float32)
        return p0, p0.sum(1), alpha, st

    return gen, cfg


def candidates(prob, deg, frac, alpha, st, K):
    if st.get("threshold") is None:  # diffusion: as edge_diffusion.py predict
        A0 = decode_matrix(prob, deg, frac, st["variant"], st["decoder"], alpha=alpha)
    else:
        A0 = decode_matrix(prob, deg, frac, st["variant"], st["decoder"], st["threshold"], alpha)
    rest = [decode_matrix(prob, deg, frac, st["variant"], "budget+repair", alpha=a) for a in density_alphas(K, alpha)[1:]]
    return [A0] + rest


def stats(P, T, F, mode, i1):
    """P, T: (graphs, F, 12)."""
    x = np.log10(F)
    keep = ~(P[:, :, :6].min(2) < MECH_FLOOR).any(1)
    Y = np.array([response(P[i], mode) - response(P[i], mode)[i1] for i in np.where(keep)[0]])
    sl = np.array([np.polyfit(x, y, 1)[0] for y in Y])
    rho = np.array([spearman(x, y) for y in Y])
    err = np.array([[prop_errors(P[i, j], T[i, j])["logerr_E"] for j in range(len(F))] for i in range(len(P))])
    return {"graphs": int(keep.sum()), "median_slope": float(np.median(sl)),
            "slope_iqr": [float(np.percentile(sl, 25)), float(np.percentile(sl, 75))],
            "share_positive": float((sl > 0).mean()), "median_spearman": float(np.median(rho)),
            "median_logerrE": {str(f): float(np.median(err[:, j])) for j, f in enumerate(F)},
            "median_response": {str(f): float(np.median(Y[:, j])) for j, f in enumerate(F)}}, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcla", nargs="*", default=[], help="name=checkpoint template with {s}")
    ap.add_argument("--diffusion", nargs="*", default=[], help="name=checkpoint template with {s}")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--mode", choices=["iso", "z"], default="iso")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.707, 1.0, 1.414, 2.0])
    ap.add_argument("--budgets", type=int, nargs="+", default=[1, 20, 50, 100])
    ap.add_argument("--K", type=int, default=20, help="strut-budget candidates (best-of-K)")
    ap.add_argument("--n-cand", type=int, default=10)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="experiments/results/controllability/fe_search")
    args = ap.parse_args()
    assert 1.0 in args.factors and args.K in args.budgets and sorted(args.budgets) == args.budgets

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    F = np.array(args.factors)
    i1 = int(np.where(F == 1.0)[0][0])
    os.makedirs(args.out, exist_ok=True)
    ed = load_diffusion() if args.diffusion else None
    specs = [(s.split("=", 1), "pcla") for s in args.pcla] + [(s.split("=", 1), "diffusion") for s in args.diffusion]
    allP, out = {}, {"mode": args.mode, "factors": args.factors, "budgets": args.budgets, "K": args.K,
                     "graphs_per_seed": args.limit, "seeds": args.seeds, "methods": {}}
    for seed in args.seeds:
        test, T = None, None
        for (name, tmpl), kind in specs:
            path = tmpl.format(s=seed)
            gen, cfg = pcla_generator(path, device, args.mode) if kind == "pcla" else \
                diffusion_generator(ed, path, device, args.mode)
            if test is None:
                _, _, loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"])
                test = [loader.dataset[i].cpu() for i in range(min(args.limit, len(loader.dataset)))]
                gtj = [(d.frac_coords.numpy().astype(float), upper_edges(true_adjacency(d)),
                        d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float))
                       for d in test]
                with Pool(args.workers) as pool:
                    Pgt = np.array(pool.map(fe_props, gtj, chunksize=2))
                T = np.array([[scale_target(Pgt[i], f, args.mode) for f in F] for i in range(len(test))])
            t0, jobs = time.time(), []
            for i, d in enumerate(test):
                frac = d.frac_coords.numpy().astype(float)
                L, An = d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float)
                for j, f in enumerate(F):
                    prob, deg, alpha, st = gen(d.clone(), float(f))
                    cands = candidates(prob, deg, frac, alpha, st, args.K)
                    sym = np.maximum(prob, prob.T).astype(np.float32)
                    jobs.append((frac, L, An, T[i, j], cands, sym, args.budgets, args.n_cand))
            print(f"seed {seed} {name}: {len(jobs)} jobs generated in {time.time() - t0:.0f}s; FE search ...", flush=True)
            t0 = time.time()
            with Pool(args.workers) as pool:
                P = np.array(pool.map(search_job, jobs, chunksize=1))  # (graphs*F, budgets, 12)
            P = P.reshape(len(test), len(F), len(args.budgets), 12)
            print(f"  done in {time.time() - t0:.0f}s", flush=True)
            for k, b in enumerate(args.budgets):
                key = (name, b)
                allP.setdefault(key, []).append((P[:, :, k], T))
                r, _ = stats(P[:, :, k], T, F, args.mode, i1)
                out["methods"].setdefault(name, {}).setdefault(str(b), {})[str(seed)] = r
                print(f"  budget {b:4d}: slope {r['median_slope']:.3f}, positive {r['share_positive']:.2f}, "
                      f"err f=0.5/1/2 {r['median_logerrE'][str(F[0])]:.3f}/{r['median_logerrE']['1.0']:.3f}/"
                      f"{r['median_logerrE'][str(F[-1])]:.3f}", flush=True)
            np.savez_compressed(os.path.join(args.out, f"search_{args.mode}_{name.replace(' ', '_')}_seed{seed}.npz"),
                                props=P, targets=T, factors=F, budgets=np.array(args.budgets))
    curves = {}
    for (name, b), parts in allP.items():
        P = np.concatenate([p for p, _ in parts])
        T = np.concatenate([t for _, t in parts])
        r, Y = stats(P, T, F, args.mode, i1)
        out["methods"][name][str(b)]["pooled"] = r
        curves[(name, b)] = Y
    with open(os.path.join(args.out, f"search_{args.mode}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    lines = [f"Mode {args.mode}; seeds {args.seeds}; {args.limit} graphs per seed; factors {args.factors}; "
             f"pooled over seeds (per-seed values in the JSON)", "",
             "| Generator | FE evaluations | median slope (ideal 1) | IQR | positive slope | Spearman | "
             "err f=0.5 | err f=1 | err f=2 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in out["methods"].items():
        for b in args.budgets:
            r = rows[str(b)]["pooled"]
            e = r["median_logerrE"]
            lines.append(f"| {name} | {b if b > 1 else '1 (generator only)'} | {r['median_slope']:.3f} | "
                         f"{r['slope_iqr'][0]:.2f} – {r['slope_iqr'][1]:.2f} | {r['share_positive']:.2f} | "
                         f"{r['median_spearman']:.2f} | {e[str(F[0])]:.3f} | {e['1.0']:.3f} | {e[str(F[-1])]:.3f} |")
    lines += ["", "err = median log10 error of E to the scaled target (0.1 = 26 %, 0.3 = factor 2)."]
    with open(os.path.join(args.out, f"search_{args.mode}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.log10(F)
        names = list(out["methods"])
        fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.8), dpi=200, sharey=True, squeeze=False)
        cols = ["#9aa0a6", "#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9"]
        for ax, name in zip(axes[0], names):
            ax.plot(x, x, color="#8a8a85", lw=1, ls="--", label="ideal")
            for b, c in zip(args.budgets, cols):
                Y = curves[(name, b)]
                q1, q2, q3 = np.percentile(Y, [25, 50, 75], axis=0)
                ax.plot(x, q2, color=c, lw=2, marker="o", ms=3.5, label=f"{b} FE" if b > 1 else "generator only")
                ax.fill_between(x, q1, q3, color=c, alpha=0.10, lw=0)
            ax.axhline(0, color="#d0d0cc", lw=0.8)
            ax.set_title(name, fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{f:g}" for f in F])
            ax.set_xlabel("target change f")
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("FE response (log10, rel. to f = 1)" if args.mode == "iso" else "FE anisotropy change")
        axes[0][0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"search_{args.mode}.png"))
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
