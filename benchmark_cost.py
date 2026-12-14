"""Computational cost of the generators (paper table).

For the first --limit test graphs, times one generation per graph (network
forward + decoding to a valid periodic structure) for each checkpoint, plus one
beam-FE evaluation of the generated structure. GPU times are synchronised.
Training times per epoch are read from the logs if given.

Example (PowerShell, Thesis folder)
    python benchmark_cost.py --limit 200 `
        --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" "MLP decoder=experiments/abl_mlpdec_seed42/best.pt" `
        --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --diffusion-steps 1 100 `
        --out experiments/results/cost
"""

import argparse
import importlib.util
import json
import os
import time

import numpy as np
import torch

from data import build_dataloaders
from decoding import decode_matrix
from fe_metrics import fe_props, upper_edges
from inference import decode_with, decoder_settings, edge_probabilities
from model import load_checkpoint


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_diffusion():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("edge_diffusion", os.path.join(here, "baselines", "edge_diffusion.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)
    return ed


def bench(gen, graphs, device, warmup=5):
    """gen(d) -> adjacency; returns per-graph (net+decode seconds, FE seconds, nodes)."""
    for d in graphs[:warmup]:
        gen(d)
    rows = []
    for d in graphs:
        sync(device)
        t0 = time.perf_counter()
        A = gen(d)
        sync(device)
        t1 = time.perf_counter()
        fe_props((d.frac_coords.numpy().astype(float), upper_edges(A),
                  d.lengths.reshape(-1).numpy().astype(float), d.angles.reshape(-1).numpy().astype(float)))
        rows.append((t1 - t0, time.perf_counter() - t1, d.num_nodes))
    return np.array(rows)


def epoch_seconds(log):
    import re

    if not log or not os.path.exists(log):
        return None
    s = [int(x) for x in re.findall(r"epoch \d+/\d+ .*?\| (\d+)s", open(log, errors="ignore").read())]
    return float(np.mean(s)) if s else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcla", nargs="*", default=[], help="name=checkpoint")
    ap.add_argument("--diffusion", nargs="*", default=[], help="name=checkpoint")
    ap.add_argument("--diffusion-steps", type=int, nargs="+", default=[1])
    ap.add_argument("--logs", nargs="*", default=[], help="name=training log (for s/epoch)")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="experiments/results/cost")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    logs = dict(x.split("=", 1) for x in args.logs)
    rows, cfg_seed = [], None
    test = None

    def graphs_for(cfg):
        nonlocal test, cfg_seed
        if test is None:
            _, _, loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"])
            test, cfg_seed = [loader.dataset[i] for i in range(min(args.limit, len(loader.dataset)))], cfg["seed"]
        return test

    for spec in args.pcla:
        name, path = spec.split("=", 1)
        model, ck = load_checkpoint(path, device)
        model.eval()
        settings = decoder_settings(path, "generation")
        g = graphs_for(ck["config"])

        def gen(d, model=model, settings=settings):
            prob, deg = edge_probabilities(model, d, device, "generation")
            return decode_with(prob, deg, d.frac_coords.cpu().numpy().astype(float), settings)

        r = bench(gen, g, device)
        rows.append((name, n_params(model), r, logs.get(name)))
        print(f"{name}: {1000 * r[:, 0].mean():.1f} ms/graph, FE {1000 * r[:, 1].mean():.1f} ms", flush=True)

    if args.diffusion:
        ed = load_diffusion()
    for spec in args.diffusion:
        name, path = spec.split("=", 1)
        model, cfg = ed.load(path, device)
        summ = os.path.join(os.path.dirname(os.path.abspath(path)), "predictions")
        g = graphs_for(cfg)
        for S in args.diffusion_steps:
            f = os.path.join(summ, f"edge_diffusion_summary_k{S}.json")
            if not os.path.exists(f):
                f = os.path.join(summ, "edge_diffusion_summary.json")
            alpha = json.load(open(f, encoding="utf-8"))["alpha"]

            def gen(d, S=S, alpha=alpha):
                b = d.clone().to(device)
                gg = torch.Generator(device=device).manual_seed(0)
                _, p0 = model.sample(b, gg, S)
                p0 = p0.cpu().numpy().astype(np.float32)
                return decode_matrix(p0, p0.sum(1), d.frac_coords.numpy().astype(float), "tie_mean",
                                     "budget+dangle+repair", alpha=alpha)

            r = bench(gen, g, device)
            label = f"{name} ({S} step{'s' if S > 1 else ''})"
            rows.append((label, n_params(model), r, logs.get(name)))
            print(f"{label}: {1000 * r[:, 0].mean():.1f} ms/graph, FE {1000 * r[:, 1].mean():.1f} ms", flush=True)

    os.makedirs(args.out, exist_ok=True)
    out = {"device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           "graphs": len(test) if test else 0, "seed": cfg_seed, "methods": {}}
    lines = [f"Device: {out['gpu'] or 'CPU'}; {out['graphs']} test graphs; one generation per graph",
             "", "| Method | Parameters | Train s/epoch | Generate ms/graph (mean) | median | FE ms/structure |",
             "|---|---|---|---|---|---|"]
    for name, p, r, log in rows:
        ep = epoch_seconds(log)
        out["methods"][name] = {"parameters": int(p), "train_s_per_epoch": ep,
                                "generate_ms_mean": float(1000 * r[:, 0].mean()),
                                "generate_ms_median": float(1000 * np.median(r[:, 0])),
                                "fe_ms_mean": float(1000 * r[:, 1].mean()),
                                "nodes_mean": float(r[:, 2].mean())}
        m = out["methods"][name]
        lines.append(f"| {name} | {p:,} | {ep:.0f} |" if ep else f"| {name} | {p:,} | - |")
        lines[-1] += f" {m['generate_ms_mean']:.1f} | {m['generate_ms_median']:.1f} | {m['fe_ms_mean']:.1f} |"
    with open(os.path.join(args.out, "cost.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out, "cost.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
