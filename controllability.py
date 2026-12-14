"""Controllability test: does the generated structure follow a changed target?

For the first --limit test graphs the nodes and the lattice are kept and the
target is changed by a factor f (the same noise / latent for every f, so only
the condition differs). Each generated structure is evaluated with beam FE.

    --mode iso   E1, E2, E3, G23, G13, G12 all scaled by f (stiffer / softer cell)
    --mode z     only E3 scaled by f (direction-specific stiffness)

Response per graph (relative to f = 1 of the same graph):
    iso   y = mean log10 of the six FE moduli
    z     y = log10 E3 - mean(log10 E1, log10 E2)   (anisotropy towards z)
Summary: median slope dy / dlog10(f) over graphs (1 = the FE response follows the
target exactly, 0 = no control), share of graphs with a positive slope, Spearman
rank correlation between f and y, strut count relative to f = 1, mechanisms.

Example (PowerShell, Thesis folder)
    python controllability.py --mode iso --limit 200 --workers 6 `
        --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" "MLP decoder=experiments/abl_mlpdec_seed42/best.pt" `
        --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/controllability/generator_seed42
"""

import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from data import build_dataloaders
from decoding import decode_matrix
from fe_metrics import MECH_FLOOR, fe_props, upper_edges
from inference import decode_with, decoder_settings, edge_probabilities
from model import load_checkpoint


def scaled(d, f, mode):
    y, g, p = d.young.clone().float(), d.shear.clone().float(), d.poisson.clone().float()
    if mode == "iso":
        y, g = y * f, g * f
    else:
        y = y.reshape(-1).clone()
        y[2] = y[2] * f
        y = y.reshape(d.young.shape)
    return y, g, p


def response(P, mode):
    """P: (F, 12) FE properties of one graph over the factors -> (F,) response."""
    lm = np.log10(np.maximum(P[:, :6], MECH_FLOOR))
    if mode == "iso":
        return lm.mean(1)
    return lm[:, 2] - lm[:, :2].mean(1)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def load_diffusion():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("edge_diffusion", os.path.join(here, "baselines", "edge_diffusion.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)
    return ed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcla", nargs="*", default=[], help="name=checkpoint")
    ap.add_argument("--diffusion", nargs="*", default=[], help="name=checkpoint (1-step sampling)")
    ap.add_argument("--mode", choices=["iso", "z"], default="iso")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.5, 0.707, 1.0, 1.414, 2.0])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="experiments/results/controllability/generator")
    args = ap.parse_args()
    assert 1.0 in args.factors, "the factors must include 1.0"

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    F = np.array(args.factors)
    i1 = int(np.where(F == 1.0)[0][0])
    test = None

    def graphs(cfg):
        nonlocal test
        if test is None:
            _, _, loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"])
            test = [loader.dataset[i] for i in range(min(args.limit, len(loader.dataset)))]
        return test

    gens = []
    for spec in args.pcla:
        name, path = spec.split("=", 1)
        model, ck = load_checkpoint(path, device)
        model.eval()
        settings = decoder_settings(path, "generation")

        def gen(d, f, model=model, settings=settings):
            prob, deg = edge_probabilities(model, d, device, "generation", condition=scaled(d.to(device), f, args.mode))
            return decode_with(prob, deg, d.frac_coords.cpu().numpy().astype(float), settings)

        gens.append((name, gen, ck["config"]))
    if args.diffusion:
        ed = load_diffusion()
    for spec in args.diffusion:
        name, path = spec.split("=", 1)
        model, cfg = ed.load(path, device)
        f_sum = os.path.join(os.path.dirname(os.path.abspath(path)), "predictions", "edge_diffusion_summary_k1.json")
        alpha = json.load(open(f_sum, encoding="utf-8"))["alpha"]

        def gen(d, f, model=model, alpha=alpha):
            b = d.clone().to(device)
            b.young, b.shear, b.poisson = scaled(b, f, args.mode)
            g = torch.Generator(device=device).manual_seed(12345 + int(d.num_nodes))  # same noise for every f
            _, p0 = model.sample(b, g, 1)
            p0 = p0.cpu().numpy().astype(np.float32)
            return decode_matrix(p0, p0.sum(1), d.frac_coords.cpu().numpy().astype(float), "tie_mean",
                                 "budget+dangle+repair", alpha=alpha)

        gens.append((name, gen, cfg))

    os.makedirs(args.out, exist_ok=True)
    out = {"mode": args.mode, "factors": args.factors, "graphs": None, "methods": {}}
    curves = {}
    for name, gen, cfg in gens:
        G = graphs(cfg)
        t0, jobs, struts = time.time(), [], np.zeros((len(G), len(F)))
        for i, d in enumerate(G):
            d = d.cpu()
            frac = d.frac_coords.numpy().astype(float)
            L, A_ = d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float)
            for j, f in enumerate(F):
                A = gen(d, float(f))
                struts[i, j] = np.triu(A, 1).sum()
                jobs.append((frac, upper_edges(A), L, A_))
        print(f"{name}: generated {len(jobs)} structures in {time.time() - t0:.0f}s; FE ...", flush=True)
        with Pool(args.workers) as pool:
            P = np.array(pool.map(fe_props, jobs, chunksize=4)).reshape(len(G), len(F), 12)
        x = np.log10(F)
        mech = (P[:, :, :6].min(2) < MECH_FLOOR)
        slopes, rhos, Y = [], [], []
        for i in range(len(G)):
            if mech[i].any():
                continue
            y = response(P[i], args.mode)
            y = y - y[i1]
            Y.append(y)
            slopes.append(float(np.polyfit(x, y, 1)[0]))
            rhos.append(spearman(x, y))
        Y, slopes, rhos = np.array(Y), np.array(slopes), np.array(rhos)
        rel = struts / np.maximum(struts[:, [i1]], 1)
        res = {
            "graphs_used": int(len(slopes)),
            "graphs_with_mechanism": int(mech.any(1).sum()),
            "median_slope": float(np.median(slopes)),
            "mean_slope": float(np.mean(slopes)),
            "slope_iqr": [float(np.percentile(slopes, 25)), float(np.percentile(slopes, 75))],
            "share_positive_slope": float((slopes > 0).mean()),
            "median_spearman": float(np.median(rhos)),
            "share_monotone_increasing": float((np.diff(Y, axis=1) >= -1e-9).all(1).mean()),
            "share_structure_changed": float((np.abs(rel - 1).max(1) > 0).mean()),
            "median_response_per_factor": {str(f): float(np.median(Y[:, j])) for j, f in enumerate(F)},
            "median_struts_relative": {str(f): float(np.median(rel[:, j])) for j, f in enumerate(F)},
        }
        out["methods"][name] = res
        out["graphs"] = len(G)
        curves[name] = Y
        np.savez_compressed(os.path.join(args.out, f"control_{args.mode}_{name.replace(' ', '_')}.npz"),
                            factors=F, props=P, struts=struts)
        print(f"  median slope {res['median_slope']:.3f} (ideal 1), positive {res['share_positive_slope']:.2f}, "
              f"Spearman {res['median_spearman']:.2f}, struts x{res['median_struts_relative'][str(F[0])]:.2f}"
              f"..x{res['median_struts_relative'][str(F[-1])]:.2f}", flush=True)

    with open(os.path.join(args.out, f"control_{args.mode}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    lines = [f"Mode {args.mode}; {out['graphs']} test graphs; factors {args.factors}", "",
             "| Method | median slope (ideal 1) | IQR | positive slope | Spearman | monotone | structure changed | mechanisms |",
             "|---|---|---|---|---|---|---|---|"]
    for n, r in out["methods"].items():
        lines.append(f"| {n} | {r['median_slope']:.3f} | {r['slope_iqr'][0]:.2f} – {r['slope_iqr'][1]:.2f} | "
                     f"{r['share_positive_slope']:.2f} | {r['median_spearman']:.2f} | {r['share_monotone_increasing']:.2f} | "
                     f"{r['share_structure_changed']:.2f} | {r['graphs_with_mechanism']} |")
    with open(os.path.join(args.out, f"control_{args.mode}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.log10(F)
        fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=200)
        ax.plot(x, x, color="#8a8a85", lw=1, ls="--", label="ideal (response = target)")
        for (n, Y), c in zip(curves.items(), ["#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9"]):
            q1, q2, q3 = np.percentile(Y, [25, 50, 75], axis=0)
            ax.plot(x, q2, color=c, lw=2, marker="o", ms=4, label=n)
            ax.fill_between(x, q1, q3, color=c, alpha=0.15, lw=0)
        ax.axhline(0, color="#d0d0cc", lw=0.8)
        ax.set_xlabel("target change  log10 f")
        ax.set_ylabel("FE response (rel. to f = 1)" if args.mode == "iso" else "FE anisotropy change")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{f:g}" for f in F])
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"control_{args.mode}.png"))
    except Exception as e:  # plot is optional
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
