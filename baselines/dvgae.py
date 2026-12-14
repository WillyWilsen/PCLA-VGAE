"""DVGAE baseline of Khanghah, Wang and Xu (ASME JCISE 25(2) 021003, 2025).

    encoder       two-layer GCN on the node coordinates -> mu, log sigma^2
    edge decoder  A_hat = sigmoid(Z Z^T)
    node decoder  X_hat = A ReLU(A Z W0) W1
    loss          L_adj (BCE) + 1/2 ||X - X_hat||^2 + KL(q(Z) || N(0, I)),  all weights 1

Settings follow the paper and the original baseline code: hidden 64, latent 32,
Adam lr 1e-3, 50 epochs, best epoch by validation loss. Two variants share the
model and differ only in what the encoder sees:
    --encoder-edges true   reconstruction, the encoder sees the true graph (paper)
    --encoder-edges none   generation from nodes, the encoder sees no edges
Predictions are written for threshold 0.5 (paper) and for the threshold that
maximises the mean F1 on validation.

A plain state dict from the original baseline code (best_dvgae_model.pt) can be
passed to predict directly.

Example
    python baselines/dvgae.py predict --checkpoint best_dvgae_model.pt --seed 42 --output-dir experiments/dvgae_original_seed42/predictions
    python baselines/dvgae.py train --run-name dvgae_rec_seed42 --seed 42 --encoder-edges true
    python baselines/dvgae.py predict --checkpoint experiments/dvgae_rec_seed42/best.pt
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_adj

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import build_dataloaders  # noqa: E402
from predictions import save_predictions, upper_pairs  # noqa: E402

TUNE_THRESHOLDS = np.round(np.arange(0.05, 0.996, 0.005), 3)


class VGAEEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.gcn_hidden = GCNConv(input_dim, hidden_dim)
        self.gcn_mu = GCNConv(hidden_dim, latent_dim)
        self.gcn_logvar = GCNConv(hidden_dim, latent_dim)

    def forward(self, x, edge_index):
        h = F.relu(self.gcn_hidden(x, edge_index))
        return self.gcn_mu(h, edge_index), self.gcn_logvar(h, edge_index)


class GraphConvDecoder(nn.Module):
    """X_hat = A ReLU(A Z W0) W1."""

    def __init__(self, latent_dim, hidden_dim, output_dim):
        super().__init__()
        self.w0 = nn.Linear(latent_dim, hidden_dim, bias=False)
        self.w1 = nn.Linear(hidden_dim, output_dim, bias=False)

    def forward(self, z, adj):
        return self.w1(adj @ F.relu(self.w0(adj @ z)))


class DVGAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, latent_dim=32):
        super().__init__()
        self.encoder = VGAEEncoder(input_dim, hidden_dim, latent_dim)
        self.node_decoder = GraphConvDecoder(latent_dim, hidden_dim, input_dim)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def forward(self, x, edge_index, encoder_edge_index, sample=True):
        n = x.size(0)
        adj = to_dense_adj(edge_index, max_num_nodes=n)[0]
        adj = torch.maximum(adj, adj.t()) * (1.0 - torch.eye(n, device=x.device))
        mu, logvar = self.encoder(x, encoder_edge_index)
        z = self.reparameterize(mu, logvar) if sample else mu
        return self.node_decoder(z, adj), torch.sigmoid(z @ z.t()), mu, logvar, adj


def loss_terms(x, out, pos_weight="none"):
    """Paper setting: plain BCE. pos_weight='balanced' (stronger-baseline variant)
    weights the strut entries by #non-struts / #struts, as in PCLA-VGAE."""
    node_hat, adj_hat, mu, logvar, adj = out
    if pos_weight == "balanced":
        n_pos = adj.sum()
        w = torch.where(adj > 0, (adj.numel() - n_pos) / (n_pos + 1e-8), torch.ones_like(adj))
        l_adj = (w * F.binary_cross_entropy(adj_hat, adj, reduction="none")).sum() / w.sum()
    else:
        l_adj = F.binary_cross_entropy(adj_hat, adj)
    l_node = 0.5 * F.mse_loss(node_hat, x)
    l_kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return l_adj, l_node, l_kl


def encoder_edges(b, mode):
    if mode == "true":
        return b.edge_index
    return torch.zeros((2, 0), dtype=torch.long, device=b.edge_index.device)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, mode, optimizer=None, limit=None, pos_weight="none", kl_weight=1.0):
    train = optimizer is not None
    model.train(train)
    sums, n = np.zeros(4), 0
    with torch.set_grad_enabled(train):
        for i, b in enumerate(loader):
            if limit and i >= limit:
                break
            b = b.to(device)
            out = model(b.cart_coords, b.edge_index, encoder_edges(b, mode), sample=train)
            l_adj, l_node, l_kl = loss_terms(b.cart_coords, out, pos_weight)
            loss = l_adj + l_node + kl_weight * l_kl
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            sums += [loss.item(), l_adj.item(), l_node.item(), l_kl.item()]
            n += 1
    return dict(zip(("total", "adj", "node", "kl"), sums / max(n, 1)))


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    train_loader, valid_loader, _ = build_dataloaders(
        args.train_size, args.valid_size, 1, args.seed
    )
    model = DVGAE(3, args.hidden_dim, args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {
        "model_type": "DVGAE",
        "input_dim": 3,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "encoder_edges": args.encoder_edges,
        "seed": args.seed,
        "train_size": args.train_size,
        "valid_size": args.valid_size,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "pos_weight": args.pos_weight,
        "kl_weight": args.kl_weight,
    }
    history, best, start = [], np.inf, 1
    last = os.path.join(run_dir, "last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        print(f"resumed at epoch {start}")
    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, args.encoder_edges, optimizer, args.limit,
                       args.pos_weight, args.kl_weight)
        va = run_epoch(model, valid_loader, device, args.encoder_edges, None, args.limit,
                       args.pos_weight, args.kl_weight)
        is_best = va["total"] < best
        if is_best:
            best = va["total"]
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch, "config": config},
                os.path.join(run_dir, "best.pt"),
            )
        history.append(
            {
                "epoch": epoch,
                **{f"train_{k}": v for k, v in tr.items()},
                **{f"valid_{k}": v for k, v in va.items()},
            }
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "history": history,
                "best": best,
                "config": config,
            },
            last,
        )
        with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(
            f"epoch {epoch:03d}/{args.epochs} | train {tr['total']:.4f} | valid {va['total']:.4f}"
            f" (adj {va['adj']:.4f}, node {va['node']:.4f}, kl {va['kl']:.4f})"
            f" | {time.time() - t0:.0f}s" + (" *" if is_best else ""),
            flush=True,
        )
        deadline = os.environ.get("RUN_DEADLINE")
        if deadline and time.time() > float(deadline) and epoch < args.epochs:
            print(f"deadline reached after epoch {epoch}: run again with --resume", flush=True)
            sys.exit(3)


@torch.no_grad()
def probabilities(model, dataset, device, mode, limit=None):
    out = []
    for i, d in enumerate(dataset):
        if limit and i >= limit:
            break
        b = d.to(device)
        node_hat, adj_hat, _, _, adj = model(
            b.cart_coords, b.edge_index, encoder_edges(b, mode), sample=False
        )
        out.append(
            (
                adj_hat.cpu().numpy(),
                adj.cpu().numpy().astype(np.uint8),
                node_hat.cpu().numpy(),
                b.cart_coords.cpu().numpy(),
            )
        )
    return out


def node_r2(x_hat, x):
    return 1.0 - ((x - x_hat) ** 2).sum() / max(((x - x.mean(0)) ** 2).sum(), 1e-12)


def predict(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(args.checkpoint, map_location=device)
    if "config" not in ck:
        ck = {
            "model_state_dict": ck,
            "config": {
                "input_dim": 3,
                "hidden_dim": 64,
                "latent_dim": 32,
                "encoder_edges": "true",
                "seed": args.seed,
                "train_size": 8000,
                "valid_size": 2000,
            },
        }
        print(f"plain state dict: assuming the original baseline settings, split seed {args.seed}")
    cfg = ck["config"]
    model = DVGAE(cfg["input_dim"], cfg["hidden_dim"], cfg["latent_dim"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    mode = cfg["encoder_edges"]
    _, valid_loader, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], 1, cfg["seed"]
    )

    valid = probabilities(model, valid_loader.dataset, device, mode, args.limit_valid)
    f1 = np.zeros(len(TUNE_THRESHOLDS))
    for prob, adj, _, _ in valid:
        iu = np.triu_indices(len(adj), k=1)
        s, y = prob[iu], adj[iu].astype(bool)
        pred = s[:, None] >= TUNE_THRESHOLDS[None]
        tp = (pred & y[:, None]).sum(0)
        f1 += 2 * tp / np.maximum(pred.sum(0) + y.sum(), 1)
    tuned = float(TUNE_THRESHOLDS[int(np.argmax(f1))])
    print(f"validation-tuned threshold {tuned:.3f} (mean F1 {f1.max() / len(valid):.4f})")

    test = probabilities(model, test_loader.dataset, device, mode, args.limit)
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "predictions")
    os.makedirs(out_dir, exist_ok=True)
    tag = "rec" if mode == "true" else "nodes"
    task = "reconstruction" if mode == "true" else "generation"
    inputs = "nodes" + (", true graph" if mode == "true" else "")
    for name, thr in (("t050", 0.5), ("tuned", tuned)):
        pairs = [upper_pairs(np.triu(prob >= thr, k=1)) for prob, _, _, _ in test]
        path = os.path.join(out_dir, f"dvgae_{tag}_{name}.npz")
        save_predictions(
            path,
            range(len(test)),
            [len(a) for _, a, _, _ in test],
            pairs,
            method=f"DVGAE ({task}, threshold {thr:.3f})",
            task=task,
            seed=cfg["seed"],
            threshold=thr,
            checkpoint=args.checkpoint,
            inputs=inputs,
        )
        print(f"saved {path}")
    r2 = [node_r2(xh, x) for _, _, xh, x in test]
    summary = {
        "node_r2_mean": float(np.mean(r2)),
        "node_r2_median": float(np.median(r2)),
        "tuned_threshold": tuned,
        "encoder_edges": mode,
        "num_test_graphs": len(test),
    }
    with open(os.path.join(out_dir, f"dvgae_{tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"node R2 mean {summary['node_r2_mean']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run-name", required=True)
    t.add_argument("--output-dir", default="experiments")
    t.add_argument("--encoder-edges", choices=["true", "none"], default="true")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--hidden-dim", type=int, default=64)
    t.add_argument("--latent-dim", type=int, default=32)
    t.add_argument("--train-size", type=int, default=8000)
    t.add_argument("--valid-size", type=int, default=2000)
    t.add_argument("--limit", type=int, default=None, help="graphs per split (quick check)")
    t.add_argument("--pos-weight", choices=["none", "balanced"], default="none",
                   help="none = paper; balanced = weighted BCE (stronger baseline)")
    t.add_argument("--kl-weight", type=float, default=1.0, help="1 = paper")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--device", default=None)
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--limit-valid", type=int, default=None)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="split seed for a plain state dict (best_dvgae_model.pt)",
    )
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None)
    args = ap.parse_args()
    train(args) if args.command == "train" else predict(args)


if __name__ == "__main__":
    main()
