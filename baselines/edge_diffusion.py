"""Conditional discrete edge diffusion baseline (DiGress-style, edges only).

Same task and inputs as PCLA-VGAE: node coordinates and boundary types, target
properties and lattice (same condition encoder and normalisation); the struts are
generated. Each node pair is a binary variable.

    forward process   q(e_t = 1 | e_0) = abar_t e_0 + (1 - abar_t) m
                      m = strut density of the training graphs (marginal noise,
                      Vignac et al., DiGress, ICLR 2023), cosine schedule, T steps
    denoiser          message passing on the noisy graph and on the kNN graph of the
                      node coordinates, pair features from the pair geometry and the
                      noisy edge state, time embedding; predicts p(e_0 = 1)
    loss              BCE on e_0 at a random t (unweighted, so that p(e_0) stays
                      calibrated for sampling; --pos-weight balanced is available)
    sampling          e_T ~ Bernoulli(m), then e_{t-1} ~ sum_e0 p(e_0) q(e_{t-1} | e_t, e_0)

Three generation outputs from one reverse chain per graph:
    sampled    the final sample (pure diffusion)
    threshold  final p(e_0) >= threshold (tuned on validation)
    periodic   final p(e_0) with the periodic decoding of PCLA-VGAE
               (tie_mean, budget + dangle + repair, alpha tuned on validation)
The checkpoint is chosen by the validation loss at fixed noise levels.

Example
    python baselines/edge_diffusion.py train --run-name ediff_seed42 --seed 42
    python baselines/edge_diffusion.py predict --checkpoint experiments/ediff_seed42/best.pt
    python baselines/edge_diffusion.py train --run-name ediff_smoke --seed 1 --epochs 1 --limit 30 --steps 10
    python baselines/edge_diffusion.py diagnose --checkpoint experiments/ediff_seed42/best.pt --steps-list 100 20 10 5 1
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import build_dataloaders  # noqa: E402
from decoding import ALPHAS, decode_matrix  # noqa: E402
from model import (  # noqa: E402
    N_BOUNDARY,
    ConditionEncoder,
    ConditionNormalizer,
    boundary_onehot,
    ensure_2d,
    knn_edge_index,
    mlp,
    pair_geometry,
)
from predictions import save_predictions, upper_pairs  # noqa: E402

TUNE_THRESHOLDS = np.round(np.arange(0.05, 0.996, 0.005), 3)
VALID_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)  # fractions of T for the validation loss


# ---------------------------------------------------------------- noise process
def cosine_alpha_bar(T, s=0.008):
    """abar_0 = 1 ... abar_T ~ 0 (Nichol & Dhariwal)."""
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(f / f[0], 1e-6, 1.0)


def noisy_prob(e0, abar_t, m):
    """q(e_t = 1 | e_0)."""
    return abar_t * e0 + (1.0 - abar_t) * m


def posterior_prob(p0, et, alpha_t, abar_prev, m):
    """p(e_{t-1} = 1 | e_t) = sum_{e0} p(e0) q(e_{t-1} = 1 | e_t, e0).
    Works elementwise on numpy arrays and torch tensors."""
    # q(e_t | e_{t-1} = 1) and q(e_t | e_{t-1} = 0)
    like1 = et * (alpha_t + (1 - alpha_t) * m) + (1 - et) * ((1 - alpha_t) * (1 - m))
    like0 = et * ((1 - alpha_t) * m) + (1 - et) * (alpha_t + (1 - alpha_t) * (1 - m))
    out = 0.0
    for e0, w in ((1.0, p0), (0.0, 1 - p0)):
        prior1 = abar_prev * e0 + (1 - abar_prev) * m
        u1, u0 = like1 * prior1, like0 * (1 - prior1)
        out = out + w * u1 / (u1 + u0 + 1e-12)
    return out


def symmetric_bernoulli(p, generator=None):
    """Symmetric 0/1 matrix with P(e_ij = 1) = p_ij for i < j, zero diagonal."""
    u = torch.rand(p.shape, device=p.device, generator=generator)
    upper = torch.triu((u < p).float(), diagonal=1)
    return upper + upper.t()


# ---------------------------------------------------------------- denoiser
def time_features(t, T, dim=16):
    x = torch.as_tensor([t / T], dtype=torch.float32)
    freqs = torch.exp(torch.arange(dim // 2) * (-math.log(1000.0) / (dim // 2)))
    ang = x[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.sin(ang), torch.cos(ang)], -1)


class Denoiser(nn.Module):
    def __init__(self, node_dim, cond_dim, hidden=64, layers=3, knn_k=8):
        super().__init__()
        self.knn_k = knn_k
        self.time = nn.Sequential(nn.Linear(16, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.node_in = mlp(node_dim + cond_dim + hidden, hidden, hidden)
        self.pair_in = nn.Sequential(nn.Linear(14, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        H = hidden
        self.msg = nn.ModuleList(
            [nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Linear(H, H)) for _ in range(layers)]
        )
        self.upd = nn.ModuleList(
            [nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Linear(H, H)) for _ in range(layers)]
        )
        self.pupd = nn.ModuleList(
            [nn.Sequential(nn.Linear(3 * H, H), nn.ReLU(), nn.Linear(H, H)) for _ in range(layers)]
        )
        self.hnorm = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.enorm = nn.ModuleList([nn.LayerNorm(H) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(4 * H, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, x, cond, geo, Et, knn, t, T):
        n = x.size(0)
        temb = self.time(time_features(t, T).to(x.device))
        h = self.node_in(torch.cat([x, cond.expand(n, -1), temb.expand(n, -1)], -1))
        e = self.pair_in(torch.cat([geo, Et.unsqueeze(-1)], -1))
        deg_t = Et.sum(1, keepdim=True) + 1.0
        deg_k = knn.sum(1, keepdim=True) + 1.0
        for msg, upd, pupd, hn, en in zip(self.msg, self.upd, self.pupd, self.hnorm, self.enorm):
            hi, hj = h.unsqueeze(1).expand(n, n, -1), h.unsqueeze(0).expand(n, n, -1)
            m = msg(torch.cat([hi, hj, e], -1))
            agg_t = (Et.unsqueeze(-1) * m).sum(1) / deg_t
            agg_k = (knn.unsqueeze(-1) * m).sum(1) / deg_k
            h = hn(h + upd(torch.cat([h, agg_t, agg_k], -1)))
            e = en(e + pupd(torch.cat([e, hi + hj, hi * hj], -1)))
        e = 0.5 * (e + e.transpose(0, 1))
        hi, hj = h.unsqueeze(1).expand(n, n, -1), h.unsqueeze(0).expand(n, n, -1)
        logits = self.out(torch.cat([hi + hj, hi * hj, (hi - hj).abs(), e], -1)).squeeze(-1)
        return logits.masked_fill(torch.eye(n, dtype=torch.bool, device=x.device), -20.0)


class EdgeDiffusion(nn.Module):
    def __init__(self, property_dim=12, lattice_dim=15, hidden=64, layers=3, knn_k=8,
                 steps=100, density=0.05, fusion_type="linear"):
        super().__init__()
        self.steps, self.knn_k = steps, knn_k
        self.normalizer = ConditionNormalizer(property_dim, lattice_dim)
        self.condition_encoder = ConditionEncoder(property_dim, lattice_dim, hidden, fusion_type)
        self.denoiser = Denoiser(3 + N_BOUNDARY, self.condition_encoder.out_dim, hidden, layers, knn_k)
        ab = cosine_alpha_bar(steps)
        self.register_buffer("abar", torch.tensor(ab, dtype=torch.float32))
        self.register_buffer("density", torch.tensor(float(density)))

    def inputs(self, b):
        pos, vector = b.cart_coords, b.vector
        x = torch.cat([pos, boundary_onehot(pos, vector)], -1)
        prop = torch.cat([ensure_2d(b.young), ensure_2d(b.shear), ensure_2d(b.poisson)], -1)
        lat = torch.cat([ensure_2d(b.lengths), ensure_2d(b.angles), ensure_2d(b.vector)], -1)
        cond = self.condition_encoder(*self.normalizer(prop, lat))
        geo, _ = pair_geometry(pos, vector)
        n = pos.size(0)
        ei = knn_edge_index(pos, self.knn_k)
        knn = torch.zeros(n, n, device=pos.device)
        if ei.numel():
            knn[ei[0], ei[1]] = 1.0
        return x, cond, geo, knn

    def logits(self, inp, Et, t):
        x, cond, geo, knn = inp
        return self.denoiser(x, cond, geo, Et, knn, t, self.steps)

    @torch.no_grad()
    def sample(self, b, generator=None, sample_steps=None):
        """One reverse chain. Returns (final sample, final p(e_0 = 1)).
        sample_steps < T jumps between evenly spaced noise levels t > s: the posterior
        uses alpha = abar_t / abar_s, so no retraining is needed (sample_steps = 1 is a
        single prediction from pure noise)."""
        inp = self.inputs(b)
        n = b.cart_coords.size(0)
        m = float(self.density)
        ts = sample_schedule(self.steps, sample_steps)
        E = symmetric_bernoulli(torch.full((n, n), m, device=b.cart_coords.device), generator)
        p0 = None
        for t, s in zip(ts[:-1], ts[1:]):
            p0 = torch.sigmoid(self.logits(inp, E, t))
            p0 = 0.5 * (p0 + p0.t())
            if s > 0:
                a = float(self.abar[t] / self.abar[s])
                p_prev = posterior_prob(p0, E, a, float(self.abar[s]), m)
                E = symmetric_bernoulli(p_prev, generator)
        final = symmetric_bernoulli(p0, generator)
        eye = torch.eye(n, device=p0.device)
        return final, p0 * (1 - eye)


def sample_schedule(T, sample_steps=None):
    """Decreasing noise levels T = t_0 > t_1 > ... > t_S = 0."""
    S = T if not sample_steps or sample_steps >= T else int(sample_steps)
    return [int(x) for x in np.unique(np.round(np.linspace(0, T, S + 1)).astype(int))[::-1]]


def dense_target(b):
    n = b.cart_coords.size(0)
    A = to_dense_adj(b.edge_index, max_num_nodes=n)[0]
    return torch.maximum(A, A.t()).clamp(max=1) * (1.0 - torch.eye(n, device=A.device))


def bce(logits, A, pos_weight):
    mask = ~torch.eye(A.size(0), dtype=torch.bool, device=A.device)
    lg, y = logits[mask], A[mask]
    if pos_weight == "balanced":
        pw = (y.numel() - y.sum()) / (y.sum() + 1e-8)
        return F.binary_cross_entropy_with_logits(lg, y, pos_weight=pw)
    return F.binary_cross_entropy_with_logits(lg, y)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def strut_density(dataset, limit=None):
    pos = tot = 0
    for i, d in enumerate(dataset):
        if limit and i >= limit:
            break
        n = d.cart_coords.size(0)
        A = dense_target(d)
        pos += float(A.sum()) / 2
        tot += n * (n - 1) / 2
    return pos / max(tot, 1)


def train_epoch(model, loader, device, optimizer, pos_weight, limit=None):
    model.train()
    total, k = 0.0, 0
    for i, b in enumerate(loader):
        if limit and i >= limit:
            break
        b = b.to(device)
        A0 = dense_target(b)
        t = random.randint(1, model.steps)
        Et = symmetric_bernoulli(noisy_prob(A0, model.abar[t], model.density))
        loss = bce(model.logits(model.inputs(b), Et, t), A0, pos_weight)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
        k += 1
    return total / max(k, 1)


@torch.no_grad()
def valid_loss(model, loader, device, pos_weight, limit=None):
    """Mean loss over fixed noise levels with a fixed noise seed per graph."""
    model.eval()
    total, k = 0.0, 0
    for i, b in enumerate(loader):
        if limit and i >= limit:
            break
        b = b.to(device)
        A0 = dense_target(b)
        inp = model.inputs(b)
        g = torch.Generator(device=A0.device)
        for lvl in VALID_LEVELS:
            t = max(1, int(round(lvl * model.steps)))
            g.manual_seed(1000 * i + t)
            Et = symmetric_bernoulli(noisy_prob(A0, model.abar[t], model.density), g)
            total += bce(model.logits(inp, Et, t), A0, pos_weight).item()
            k += 1
    return total / max(k, 1)


def lr_at(epoch, args):
    """Constant lr, or after --lr-decay-start a cosine decay reaching --lr-min at --epochs
    (the same schedule as train.py of PCLA-VGAE)."""
    s = args.lr_decay_start
    if s is None or epoch <= s or args.epochs <= s:
        return args.lr
    t = (epoch - s) / (args.epochs - s)
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * t))


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    train_loader, valid_loader, _ = build_dataloaders(args.train_size, args.valid_size, 1, args.seed)
    density = strut_density(train_loader.dataset, args.limit)
    model = EdgeDiffusion(12, 15, args.hidden_dim, args.layers, args.knn_k, args.steps, density).to(device)
    model.normalizer.fit(train_loader.dataset)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {
        "model_type": "EdgeDiffusion",
        "hidden_dim": args.hidden_dim,
        "layers": args.layers,
        "knn_k": args.knn_k,
        "steps": args.steps,
        "density": density,
        "pos_weight": args.pos_weight,
        "seed": args.seed,
        "train_size": args.train_size,
        "valid_size": args.valid_size,
        "learning_rate": args.lr,
        "lr_decay_start": args.lr_decay_start,
        "lr_min": args.lr_min,
        "epochs": args.epochs,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    print(f"strut density m = {density:.4f}, parameters {config['parameters']:,}", flush=True)
    history, best, start = [], np.inf, 1
    last = os.path.join(run_dir, "last.pt")
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        history, best, start = ck["history"], ck["best"], ck["epoch"] + 1
        print(f"resumed at epoch {start}", flush=True)
    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        lr = lr_at(epoch, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        tr = train_epoch(model, train_loader, device, optimizer, args.pos_weight, args.limit)
        va = valid_loss(model, valid_loader, device, args.pos_weight, args.limit_valid or args.limit)
        is_best = va < best
        if is_best:
            best = va
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": config},
                       os.path.join(run_dir, "best.pt"))
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr, "valid_loss": va})
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch, "history": history, "best": best, "config": config}, last)
        with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"epoch {epoch:03d}/{args.epochs} | train {tr:.4f} | valid {va:.4f} | "
              f"{time.time() - t0:.0f}s" + (" *" if is_best else ""), flush=True)
        deadline = os.environ.get("RUN_DEADLINE")
        if deadline and time.time() > float(deadline) and epoch < args.epochs:
            print(f"deadline reached after epoch {epoch}: run again with --resume", flush=True)
            sys.exit(3)


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    model = EdgeDiffusion(12, 15, c["hidden_dim"], c["layers"], c["knn_k"], c["steps"], c["density"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, c


def f1_score(pred, y):
    tp = int((pred & y).sum())
    return 2 * tp / max(int(pred.sum()) + int(y.sum()), 1)


@torch.no_grad()
def chains(model, dataset, device, limit, seed, sample_id=0, tag="", sample_steps=None):
    """Yields (sample, p0, true adjacency, frac) graph by graph (no list kept in memory)."""
    t0 = time.time()
    for i, d in enumerate(dataset):
        if limit and i >= limit:
            break
        b = d.clone().to(device)
        g = torch.Generator(device=device)
        g.manual_seed(seed * 1_000_003 + i * 101 + sample_id)
        E, p0 = model.sample(b, g, sample_steps)
        yield (E.cpu().numpy().astype(np.uint8), p0.cpu().numpy().astype(np.float32),
               dense_target(b).cpu().numpy().astype(np.uint8), b.frac_coords.cpu().numpy())
        if (i + 1) % 250 == 0:
            print(f"  {tag} {i + 1} graphs, {time.time() - t0:.0f}s", flush=True)


def periodic(p0, frac, alpha):
    return decode_matrix(p0, p0.sum(1), frac, "tie_mean", "budget+dangle+repair", alpha=alpha)


def predict(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load(args.checkpoint, device)
    _, valid_loader, test_loader = build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"])
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "predictions")
    os.makedirs(out_dir, exist_ok=True)

    f1_thr = np.zeros(len(TUNE_THRESHOLDS))
    f1_alpha = np.zeros(len(ALPHAS))
    f1_sampled, nv = 0.0, 0
    for E, p0, A, frac in chains(model, valid_loader.dataset, device, args.limit_valid, cfg["seed"] + 7,
                                 tag="valid", sample_steps=args.sample_steps):
        iu = np.triu_indices(len(A), 1)
        s, y = p0[iu], A[iu].astype(bool)
        pred = s[:, None] >= TUNE_THRESHOLDS[None]
        tp = (pred & y[:, None]).sum(0)
        f1_thr += 2 * tp / np.maximum(pred.sum(0) + y.sum(), 1)
        f1_sampled += f1_score(E[iu].astype(bool), y)
        for k, a in enumerate(ALPHAS):
            f1_alpha[k] += f1_score(periodic(p0, frac, a)[iu].astype(bool), y)
        nv += 1
    nv = max(nv, 1)
    thr, alpha = float(TUNE_THRESHOLDS[int(np.argmax(f1_thr))]), float(ALPHAS[int(np.argmax(f1_alpha))])
    print(f"validation F1: sampled {f1_sampled / nv:.4f} | threshold {thr:.3f} {f1_thr.max() / nv:.4f}"
          f" | periodic alpha {alpha:.2f} {f1_alpha.max() / nv:.4f}", flush=True)

    summary = {"threshold": thr, "alpha": alpha, "valid_graphs": nv,
               "valid_f1": {"sampled": f1_sampled / nv, "threshold": float(f1_thr.max() / nv),
                            "periodic": float(f1_alpha.max() / nv)},
               "steps": cfg["steps"], "checkpoint": args.checkpoint, "samples": args.num_samples,
               "test_seconds": []}
    common = dict(task="generation", seed=cfg["seed"], checkpoint=args.checkpoint,
                  inputs="nodes, lattice, target properties", steps=cfg["steps"])
    for s in range(args.num_samples):
        t0 = time.time()
        n_nodes, outs = [], {"sampled": [], "threshold": [], "periodic": []}
        for E, p0, A, frac in chains(model, test_loader.dataset, device, args.limit, cfg["seed"],
                                     sample_id=s, tag=f"test s{s}", sample_steps=args.sample_steps):
            n_nodes.append(len(A))
            outs["sampled"].append(upper_pairs(E))
            outs["threshold"].append(upper_pairs(np.triu(p0 >= thr, 1)))
            outs["periodic"].append(upper_pairs(np.triu(periodic(p0, frac, alpha), 1)))
        suffix = ("" if s == 0 else f"_s{s}") + (f"_k{args.sample_steps}" if args.sample_steps else "")
        for name, pairs in outs.items():
            path = os.path.join(out_dir, f"edge_diffusion_gen_{name}{suffix}.npz")
            save_predictions(path, range(len(n_nodes)), n_nodes, pairs,
                             method=f"Edge diffusion ({name}"
                             + (f", {args.sample_steps} steps)" if args.sample_steps else ")"), decoding=name, threshold=thr, alpha=alpha,
                             sample=s, **common)
            print(f"saved {path}", flush=True)
        summary["test_seconds"].append(time.time() - t0)
        ksuf = f"_k{args.sample_steps}" if args.sample_steps else ""
        with open(os.path.join(out_dir, f"edge_diffusion_summary{ksuf}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def diagnose(args):
    """Validation F1 (sampled, threshold, periodic) and time per graph for several numbers of
    sampling steps, with the trained model (no retraining)."""
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load(args.checkpoint, device)
    _, valid_loader, _ = build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"])
    rows = {}
    for S in args.steps_list:
        f1_thr, f1_alpha = np.zeros(len(TUNE_THRESHOLDS)), np.zeros(len(ALPHAS))
        f1_s, nv, t0 = 0.0, 0, time.time()
        sample_time = 0.0
        it = chains(model, valid_loader.dataset, device, args.limit_valid, cfg["seed"] + 7, tag=f"S={S}",
                    sample_steps=S)
        while True:
            ts = time.time()
            try:
                E, p0, A, frac = next(it)
            except StopIteration:
                break
            sample_time += time.time() - ts
            iu = np.triu_indices(len(A), 1)
            sc, y = p0[iu], A[iu].astype(bool)
            pred = sc[:, None] >= TUNE_THRESHOLDS[None]
            tp = (pred & y[:, None]).sum(0)
            f1_thr += 2 * tp / np.maximum(pred.sum(0) + y.sum(), 1)
            f1_s += f1_score(E[iu].astype(bool), y)
            for k, a in enumerate(ALPHAS):
                f1_alpha[k] += f1_score(periodic(p0, frac, a)[iu].astype(bool), y)
            nv += 1
        nv = max(nv, 1)
        rows[S] = {"sampled": f1_s / nv, "threshold": float(f1_thr.max() / nv),
                   "threshold_value": float(TUNE_THRESHOLDS[int(np.argmax(f1_thr))]),
                   "periodic": float(f1_alpha.max() / nv), "alpha": float(ALPHAS[int(np.argmax(f1_alpha))]),
                   "seconds_per_graph": sample_time / nv, "graphs": nv}
        r = rows[S]
        print(f"steps {S:3d} | F1 sampled {r['sampled']:.4f} | threshold {r['threshold']:.4f} | periodic "
              f"{r['periodic']:.4f} | {r['seconds_per_graph'] * 1000:.0f} ms/graph", flush=True)
    out = args.out or os.path.join(os.path.dirname(args.checkpoint), "diagnose_steps.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": args.checkpoint, "seed": cfg["seed"], "trained_steps": cfg["steps"],
                   "results": rows}, f, indent=2)
    print(f"saved {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run-name", required=True)
    t.add_argument("--output-dir", default="experiments")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--lr-decay-start", type=int, default=None,
                   help="constant lr up to this epoch, then cosine decay to --lr-min at --epochs")
    t.add_argument("--lr-min", type=float, default=1e-5)
    t.add_argument("--hidden-dim", type=int, default=64)
    t.add_argument("--layers", type=int, default=3)
    t.add_argument("--knn-k", type=int, default=8)
    t.add_argument("--steps", type=int, default=100, help="diffusion steps T")
    t.add_argument("--pos-weight", choices=["none", "balanced"], default="none")
    t.add_argument("--train-size", type=int, default=8000)
    t.add_argument("--valid-size", type=int, default=2000)
    t.add_argument("--limit", type=int, default=None, help="graphs per split (quick check)")
    t.add_argument("--limit-valid", type=int, default=500, help="validation graphs for checkpoint selection")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--device", default=None)
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--limit", type=int, default=None, help="test graphs")
    p.add_argument("--limit-valid", type=int, default=300, help="validation graphs for decoder tuning")
    p.add_argument("--num-samples", type=int, default=1, help="reverse chains per test graph")
    p.add_argument("--sample-steps", type=int, default=None, help="sampling steps (default: all T)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None)
    d = sub.add_parser("diagnose", help="validation F1 and time for fewer sampling steps")
    d.add_argument("--checkpoint", required=True)
    d.add_argument("--steps-list", type=int, nargs="+", default=[100, 50, 20, 10, 5, 2, 1])
    d.add_argument("--limit-valid", type=int, default=300)
    d.add_argument("--out", default=None)
    d.add_argument("--device", default=None)
    args = ap.parse_args()
    {"train": train, "predict": predict, "diagnose": diagnose}[args.command](args)


if __name__ == "__main__":
    main()
