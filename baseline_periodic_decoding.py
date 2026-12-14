"""Periodic decoding applied to the baselines of Khanghah et al. (2025).

The thesis shows that periodic decoding makes every edge-diffusion structure
valid (DR_p 0.49 -> 1.00). This script applies the same decoding to the other
baselines, so the claim "periodic decoding is model-agnostic" covers every
generator in the comparison:

    --dvgae NAME=checkpoint   DVGAE (paper settings or weighted BCE). Edge
        probabilities are recomputed from the checkpoint; decoding = tie_mean +
        budget + dangle + repair, the budget being alpha * (sum of the
        probabilities) / 2 with alpha tuned for F1 on validation graphs (DVGAE has
        no degree head; the expected degree is the row sum of the probabilities).
    --edges NAME=predictions.npz   methods that output an edge list only (ByT5).
        Without probabilities the predicted struts are kept (score 1), missing
        periodic copies are completed (tie_max + closure), every node class gets
        at least two struts and the cell is made connected, preferring the
        shortest missing struts (score 0.4 * exp(-length / median length) < 0.5).

Each method gets a new prediction file NAME_periodic.npz (common format of
predictions.py), evaluated afterwards with evaluate_predictions.py next to the
undecoded file.

Example (PowerShell, pcla_vgae folder)
    python baseline_periodic_decoding.py --seed 42 `
        --dvgae "dvgae_nodes=experiments/dvgae_seed42/best.pt" "dvgae_wbce_nodes=experiments/dvgae_wbce_seed42/best.pt" `
        --edges "byt5_nodes=experiments/byt5_seed42/predictions/byt5_nodes.npz" `
                "byt5_cond=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" `
        --out-dir experiments/results/baseline_periodic/predictions_seed42
    python evaluate_predictions.py --seed 42 --predictions `
        experiments/dvgae_seed42/predictions/dvgae_nodes_tuned.npz experiments/results/baseline_periodic/predictions_seed42/dvgae_nodes_periodic.npz `
        experiments/byt5_seed42/predictions/byt5_nodes.npz experiments/results/baseline_periodic/predictions_seed42/byt5_nodes_periodic.npz `
        --out-dir experiments/results/baseline_periodic/byt5_seed42
"""

import argparse
import importlib.util
import json
import os

import numpy as np

from decoding import ALPHAS, decode_matrix
from predictions import load_predictions, save_predictions, to_adjacency, upper_pairs
from topology import edge_scores

VARIANT, DECODER = "tie_mean", "budget+dangle+repair"


def load_dvgae_module():
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("dvgae", os.path.join(here, "baselines", "dvgae.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def true_adj(d):
    n = d.num_nodes
    A = np.zeros((n, n), np.uint8)
    A[d.edge_index[0].numpy(), d.edge_index[1].numpy()] = 1
    A = A | A.T
    np.fill_diagonal(A, 0)
    return A


def f1(A, Y):
    iu = np.triu_indices(len(A), k=1)
    return edge_scores(A[iu].astype(bool), Y[iu].astype(bool))["f1"]


def run_dvgae(name, ckpt, seed, limit_valid, limit, device, out_dir):
    import torch

    dv = load_dvgae_module()
    ck = torch.load(ckpt, map_location=device)
    if "config" not in ck:
        ck = {"model_state_dict": ck, "config": {"input_dim": 3, "hidden_dim": 64, "latent_dim": 32,
                                                  "encoder_edges": "true", "seed": seed,
                                                  "train_size": 8000, "valid_size": 2000}}
    cfg = ck["config"]
    if int(cfg["seed"]) != seed:
        raise SystemExit(f"{ckpt}: split seed {cfg['seed']} != --seed {seed}")
    model = dv.DVGAE(cfg["input_dim"], cfg["hidden_dim"], cfg["latent_dim"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    mode = cfg["encoder_edges"]
    _, valid_loader, test_loader = dv.build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"])

    valid = dv.probabilities(model, valid_loader.dataset, device, mode, limit_valid)
    vfrac = [valid_loader.dataset[i].frac_coords.numpy().astype(float) for i in range(len(valid))]
    scores = np.zeros(len(ALPHAS))
    for (prob, adj, _, _), frac in zip(valid, vfrac):
        P = np.maximum(prob, prob.T)
        for k, a in enumerate(ALPHAS):
            scores[k] += f1(decode_matrix(P, P.sum(1), frac, VARIANT, DECODER, alpha=float(a)), adj)
    alpha = float(ALPHAS[int(np.argmax(scores))])
    print(f"{name}: validation-tuned alpha {alpha:.2f} (mean F1 {scores.max() / max(len(valid), 1):.4f})", flush=True)

    test = dv.probabilities(model, test_loader.dataset, device, mode, limit)
    pairs, nn_ = [], []
    for i, (prob, adj, _, _) in enumerate(test):
        frac = test_loader.dataset[i].frac_coords.numpy().astype(float)
        P = np.maximum(prob, prob.T)
        pairs.append(upper_pairs(decode_matrix(P, P.sum(1), frac, VARIANT, DECODER, alpha=alpha)))
        nn_.append(len(adj))
    path = os.path.join(out_dir, f"{name}_periodic.npz")
    task = "reconstruction" if mode == "true" else "generation"
    save_predictions(path, range(len(test)), nn_, pairs, method=f"{name} + periodic decoding",
                     task=task, seed=cfg["seed"], decoding=f"{VARIANT} + {DECODER}", alpha=alpha,
                     checkpoint=ckpt)
    print(f"saved {path}", flush=True)
    return {"name": name, "source": ckpt, "alpha": alpha, "graphs": len(test), "file": path}


def run_edges(name, path_in, seed, test, out_dir):
    graphs, meta = load_predictions(path_in)
    if int(meta.get("seed", seed)) != seed:
        raise SystemExit(f"{path_in}: split seed {meta.get('seed')} != --seed {seed}")
    idx, nn_, pairs = [], [], []
    for g in sorted(graphs):
        n, pr = graphs[g]
        d = test[g]
        if n != d.num_nodes:
            raise SystemExit(f"{path_in}: graph {g} has {n} nodes, the split has {d.num_nodes}")
        A = to_adjacency(n, pr).astype(np.float32)
        x = d.cart_coords.numpy().astype(float)
        D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        med = np.median(D[np.triu_indices(n, 1)]) if n > 1 else 1.0
        S = np.maximum(A, 0.4 * np.exp(-D / max(med, 1e-9))).astype(np.float32)
        np.fill_diagonal(S, 0)
        frac = d.frac_coords.numpy().astype(float)
        out = decode_matrix(S, A.sum(1), frac, "tie_max", "threshold+dangle+repair", thr=0.5)
        idx.append(g)
        nn_.append(n)
        pairs.append(upper_pairs(out))
    path = os.path.join(out_dir, f"{name}_periodic.npz")
    save_predictions(path, idx, nn_, pairs, method=f"{meta.get('method', name)} + periodic decoding",
                     task=meta.get("task", "generation"), seed=seed,
                     decoding="tie_max + closure + dangle + repair (edge list, no probabilities)",
                     source=path_in)
    print(f"{name}: {len(idx)} graphs, saved {path}", flush=True)
    return {"name": name, "source": path_in, "graphs": len(idx), "file": path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, help="split seed")
    ap.add_argument("--dvgae", nargs="*", default=[], help="NAME=checkpoint")
    ap.add_argument("--edges", nargs="*", default=[], help="NAME=predictions.npz (edge lists, e.g. ByT5)")
    ap.add_argument("--limit-valid", type=int, default=300, help="validation graphs for tuning alpha")
    ap.add_argument("--limit", type=int, default=None, help="test graphs (default: all)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="experiments/results/baseline_periodic/predictions")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_grad_enabled(False)
    done = []
    for spec in args.dvgae:
        name, ck = spec.split("=", 1)
        done.append(run_dvgae(name, ck, args.seed, args.limit_valid, args.limit, device, args.out_dir))
    if args.edges:
        from data import build_dataloaders

        _, _, test_loader = build_dataloaders(8000, 2000, batch_size=1, seed=args.seed)
        test = test_loader.dataset
        for spec in args.edges:
            name, p = spec.split("=", 1)
            done.append(run_edges(name, p, args.seed, test, args.out_dir))
    with open(os.path.join(args.out_dir, "baseline_periodic.json"), "w", encoding="utf-8") as f:
        json.dump(done, f, indent=2)
    print("next: python evaluate_predictions.py --seed", args.seed, "--predictions <original.npz> <NAME_periodic.npz> ...")


if __name__ == "__main__":
    main()
