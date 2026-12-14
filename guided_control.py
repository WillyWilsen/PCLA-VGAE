"""Controllability with guidance, and what is physically reachable.

Same protocol as controllability.py (first --limit test graphs, nodes and lattice
kept, target scaled by f; --mode iso | z), three ways to generate for target f:

  plain      PCLA-VGAE generation for condition f (z = prior mean)
  guided     surrogate guidance: starting from the prior mean, the latent z is
             optimised so that the surrogate S(soft A(z)) matches the normalised
             target f (frozen network, Adam, --steps, --lr, + --reg * |z - mu|^2 / var),
             then decoded periodically as usual. No retraining.
Targets for the errors and the search: FE of the ground-truth structure scaled by f
(the condition given to the network is the dataset label scaled by f).

  search     FE search towards target f (reachability check, --search-limit graphs):
             best of K strut budgets of the plain probabilities, then FE-guided edge
             flips (fe_search.refine_one) up to --search-budget FE evaluations.
             If even this cannot follow f, the range is limited by the nodes and
             the physics, not by the generator.

Reported per method and f: FE response (as controllability.py), median log10
error to the scaled target, and for guided the surrogate-vs-FE agreement.

Example (PowerShell, Thesis folder)
    python guided_control.py --checkpoint experiments/pcla_vgae_seed42/best.pt --mode iso `
        --limit 200 --search-limit 60 --workers 6 --out experiments/results/controllability/guided_seed42
"""

import argparse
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
from inference import decode_with, decoder_settings, true_adjacency
from model import load_checkpoint, property_loss


def scale_target(t, f, mode):
    """FE(ground truth) property vector scaled like the condition."""
    t = np.array(t, dtype=float)
    if mode == "iso":
        t[:6] *= f
    else:
        t[2] *= f
    return t


def generate(model, d, device, settings, f, mode, guided, steps, lr, reg):
    """-> (adjacency, probabilities, degrees, surrogate prediction of the final hard A in log10 / raw)."""
    b = d.clone().to(device)
    y, s, nu = scaled(b, f, mode)
    pos, vec = b.cart_coords, b.vector
    with torch.no_grad():
        cond = model.condition(y, s, nu, b.lengths, b.angles, vec)
        c_norm, lat = model.normalised(y, s, nu, b.lengths, b.angles, vec)
        ctx = model.context(pos, vec)
        mu, logvar = model.prior(ctx, cond)
    z = mu.clone()
    if guided:
        var = torch.exp(logvar).clamp_min(1e-4)
        z = z.detach().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                logits, _ = model.decode(z, ctx, cond, pos, vec)
                pred = model.predict_properties(model.soft_adjacency(logits), pos, vec, lat)
                loss = property_loss(pred, c_norm) + reg * ((z - mu) ** 2 / var).mean()
                loss.backward()
                opt.step()
        z = z.detach()
    with torch.no_grad():
        logits, deg = model.decode(z, ctx, cond, pos, vec)
        prob = torch.sigmoid(logits).cpu().numpy()
        deg = deg.cpu().numpy().reshape(-1)
        frac = d.frac_coords.cpu().numpy().astype(float)
        A = decode_with(prob, deg, frac, settings)
        At = torch.tensor(A, dtype=torch.float32, device=device)
        s_hard = model.predict_properties(At, pos, vec, lat).reshape(-1)
        nm = model.normalizer
        s_log = (s_hard * nm.prop_std + nm.prop_mean).cpu().numpy()  # log10 for the six moduli
    return A, np.maximum(prob, prob.T).astype(np.float32), deg, s_log


def search_job(job):
    frac, L, An, target, cands, prob, budget, n_cand = job
    best, bestJ = None, np.inf
    for A in cands:
        p = fe_props((frac, upper_edges(A), L, An))
        J = objective(p, target)
        if J < bestJ:
            best, bestJ, bestP = A, J, p
    steps = budget - len(cands) + 1
    if steps <= 1:
        return bestP
    r = refine_one((frac, L, An, best, prob, target, steps, n_cand))
    return r["p_end"]


def summarise(P, T, F, mode, i1):
    """P, T: (graphs, F, 12) FE properties and scaled targets."""
    x = np.log10(F)
    mech = P[:, :, :6].min(2) < MECH_FLOOR
    keep = ~mech.any(1)
    Y = np.array([response(P[i], mode) - response(P[i], mode)[i1] for i in np.where(keep)[0]])
    slopes = np.array([np.polyfit(x, y, 1)[0] for y in Y])
    rhos = np.array([spearman(x, y) for y in Y])
    err = np.array([[prop_errors(P[i, j], T[i, j])["logerr_E"] for j in range(len(F))] for i in range(len(P))])
    return {
        "graphs_used": int(keep.sum()),
        "graphs_with_mechanism": int((~keep).sum()),
        "median_slope": float(np.median(slopes)),
        "slope_iqr": [float(np.percentile(slopes, 25)), float(np.percentile(slopes, 75))],
        "share_positive_slope": float((slopes > 0).mean()),
        "median_spearman": float(np.median(rhos)),
        "median_response_per_factor": {str(f): float(np.median(Y[:, j])) for j, f in enumerate(F)},
        "median_logerrE_to_scaled_target": {str(f): float(np.median(err[:, j])) for j, f in enumerate(F)},
    }, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode", choices=["iso", "z"], default="iso")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.707, 1.0, 1.414, 2.0])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--steps", type=int, default=100, help="guidance: optimisation steps")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--reg", type=float, default=0.05, help="guidance: weight of the prior term")
    ap.add_argument("--search-limit", type=int, default=60, help="graphs for the FE search (0 = skip)")
    ap.add_argument("--search-budget", type=int, default=100, help="FE evaluations per graph and factor")
    ap.add_argument("--search-K", type=int, default=20)
    ap.add_argument("--n-cand", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="experiments/results/controllability/guided")
    args = ap.parse_args()
    assert 1.0 in args.factors

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_checkpoint(args.checkpoint, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    settings = decoder_settings(args.checkpoint, "generation")
    cfg = ck["config"]
    _, _, loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"])
    G = [loader.dataset[i] for i in range(min(args.limit, len(loader.dataset)))]
    F = np.array(args.factors)
    i1 = int(np.where(F == 1.0)[0][0])
    os.makedirs(args.out, exist_ok=True)

    # targets: FE of the ground-truth structure, scaled by f (so that f = 1 is exactly reachable)
    gt_jobs = [(d.frac_coords.numpy().astype(float), upper_edges(true_adjacency(d)),
                d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float)) for d in G]
    with Pool(args.workers) as pool:
        P_gt = np.array(pool.map(fe_props, gt_jobs, chunksize=4))
    T = np.array([[scale_target(P_gt[i], f, args.mode) for f in F] for i in range(len(G))])
    results, curves, store = {}, {}, {"factors": F, "targets": T}
    search_inputs = []
    for method in ("plain", "guided"):
        t0, jobs, S = time.time(), [], np.zeros((len(G), len(F), 12))
        for i, d in enumerate(G):
            frac = d.frac_coords.numpy().astype(float)
            L, An = d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float)
            for j, f in enumerate(F):
                A, prob, deg, s_log = generate(model, d, device, settings, float(f), args.mode,
                                               method == "guided", args.steps, args.lr, args.reg)
                S[i, j] = s_log
                jobs.append((frac, upper_edges(A), L, An))
                if method == "plain" and i < args.search_limit:
                    alphas = density_alphas(args.search_K, settings["alpha"])
                    cands = [A] + [decode_matrix(prob, deg, frac, settings["variant"], "budget+repair", alpha=a)
                                   for a in alphas[1:]]
                    search_inputs.append((frac, L, An, T[i, j], cands, prob, args.search_budget, args.n_cand))
        print(f"{method}: generated {len(jobs)} structures in {time.time() - t0:.0f}s; FE ...", flush=True)
        with Pool(args.workers) as pool:
            P = np.array(pool.map(fe_props, jobs, chunksize=4)).reshape(len(G), len(F), 12)
        res, Y = summarise(P, T, F, args.mode, i1)
        lp = np.log10(np.maximum(P[:, :, :6], MECH_FLOOR)).reshape(-1, 6)
        ls = S[:, :, :6].reshape(-1, 6)
        ok = np.isfinite(lp).all(1) & (P[:, :, :6].reshape(-1, 6).min(1) > MECH_FLOOR)
        res["surrogate_vs_FE_corr_logE"] = float(np.corrcoef(ls[ok, :3].mean(1), lp[ok, :3].mean(1))[0, 1])
        results[method], curves[method] = res, Y
        store[f"{method}_props"] = P
        store[f"{method}_surrogate_log"] = S
        print(f"  median slope {res['median_slope']:.3f}, positive {res['share_positive_slope']:.2f}, "
              f"surrogate-FE corr {res['surrogate_vs_FE_corr_logE']:.2f}", flush=True)

    if search_inputs:
        t0 = time.time()
        print(f"search: {len(search_inputs)} graph x factor jobs, up to {args.search_budget} FE each ...", flush=True)
        with Pool(args.workers) as pool:
            Ps = np.array(pool.map(search_job, search_inputs, chunksize=1))
        n = len(search_inputs) // len(F)
        Ps = Ps.reshape(n, len(F), 12)
        res, Y = summarise(Ps, T[:n], F, args.mode, i1)
        res["graphs"] = n
        results["search"], curves["search"] = res, Y
        store["search_props"] = Ps
        print(f"  search done in {time.time() - t0:.0f}s, median slope {res['median_slope']:.3f}", flush=True)

    np.savez_compressed(os.path.join(args.out, f"guided_{args.mode}.npz"), **store)
    out = {"checkpoint": args.checkpoint, "mode": args.mode, "factors": args.factors, "graphs": len(G),
           "guidance": {"steps": args.steps, "lr": args.lr, "reg": args.reg},
           "search": {"graphs": min(args.search_limit, len(G)), "budget": args.search_budget, "K": args.search_K},
           "methods": results}
    with open(os.path.join(args.out, f"guided_{args.mode}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    hdr = " | ".join(f"err f={f:g}" for f in F)
    lines = [f"Mode {args.mode}; {len(G)} graphs (search: {out['search']['graphs']}); factors {args.factors}", "",
             f"| Method | median slope (ideal 1) | IQR | positive slope | Spearman | {hdr} |",
             "|---|---|---|---|---|" + "---|" * len(F)]
    for m, r in results.items():
        errs = " | ".join(f"{r['median_logerrE_to_scaled_target'][str(f)]:.3f}" for f in F)
        lines.append(f"| {m} | {r['median_slope']:.3f} | {r['slope_iqr'][0]:.2f} – {r['slope_iqr'][1]:.2f} | "
                     f"{r['share_positive_slope']:.2f} | {r['median_spearman']:.2f} | {errs} |")
    lines += ["", "err = median log10 error of E to the scaled target (0.1 = 26 %, 0.3 = factor 2)."]
    with open(os.path.join(args.out, f"guided_{args.mode}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.log10(F)
        fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=200)
        ax.plot(x, x, color="#8a8a85", lw=1, ls="--", label="ideal")
        names = {"plain": "PCLA-VGAE", "guided": "PCLA-VGAE + surrogate guidance", "search": "FE search (reachable)"}
        for (m, Y), c in zip(curves.items(), ["#2a78d6", "#eb6834", "#1baf7a"]):
            q1, q2, q3 = np.percentile(Y, [25, 50, 75], axis=0)
            ax.plot(x, q2, color=c, lw=2, marker="o", ms=4, label=names[m])
            ax.fill_between(x, q1, q3, color=c, alpha=0.15, lw=0)
        ax.axhline(0, color="#d0d0cc", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f:g}" for f in F])
        ax.set_xlabel("target change f")
        ax.set_ylabel("FE response (log10, rel. to f = 1)" if args.mode == "iso" else "FE anisotropy change")
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"guided_{args.mode}.png"))
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
