"""Train PCLA-VGAE.

Loss per graph
    reconstruction  adj BCE + degree + KL(q || p) + prior_recon_weight * prior recon
    surrogate       sur_weight * [ |S(A_true) - c|^2 + |S(soft A_rec) - c|^2 ]
    property        prop_weight * ramp * |S(soft A_gen) - c|^2   (0 in the final model)

The best checkpoint is chosen on the validation split by --select-by.

Defaults = the final model (PCLA-VGAE with the pair-update decoder): 50 epochs,
lr 1e-3 constant to epoch 30 then cosine decay to 1e-5, checkpoint selection on
500 validation graphs.

Example
    python train.py --run-name pcla_vgae_seed42 --seed 42 --resume
    # ablation: MLP pair decoder with its original schedule
    python train.py --run-name abl_mlpdec_seed42 --seed 42 --decoder mlp --epochs 60 --lr-decay-start -1 --limit-valid 0
"""

import argparse
import math
import json
import os
import random
import sys
import time

import numpy as np
import torch

from data import build_dataloaders
from model import (
    PCLAVGAE,
    adjacency_loss,
    boundary_onehot,
    count_parameters,
    degree_loss,
    gaussian_kl,
    property_loss,
)
from topology import score_graph

SELECT = {
    "posterior_f1": lambda m: m["posterior"]["positive_f1"],
    "prior_f1": lambda m: m["prior"]["positive_f1"],
    "combined_ap": lambda m: 0.5 * (m["posterior"]["ap"] + m["prior"]["ap"]),
    "combined_ap_prop": lambda m: 0.5 * (m["posterior"]["ap"] + m["prior"]["ap"])
    + 0.25 * m["resp"],
}
LOSS_KEYS = ("total", "adj", "degree", "kl", "adj_prior", "sur", "prop")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_graph(model, b, stochastic, target=None):
    """Posterior and prior decodes; `target` = (young, shear, poisson) of another
    graph adds a generation for that target."""
    pos, vec = b.cart_coords, b.vector
    cond = model.condition(b.young, b.shear, b.poisson, b.lengths, b.angles, vec)
    p_true, lat = model.normalised(b.young, b.shear, b.poisson, b.lengths, b.angles, vec)
    ctx = model.context(pos, vec)
    mu_p, lv_p = model.prior(ctx, cond)
    mu_q, lv_q = model.posterior(pos, b.edge_index, ctx, cond, vec)
    adj_true, deg_true = model.targets(b.edge_index, pos.size(0))
    logit_q, deg_q = model.decode(model.sample(mu_q, lv_q, stochastic), ctx, cond, pos, vec)
    logit_p, deg_p = model.decode(model.sample(mu_p, lv_p, stochastic), ctx, cond, pos, vec)
    o = dict(
        adj_true=adj_true,
        deg_true=deg_true,
        logit_q=logit_q,
        deg_q=deg_q,
        logit_p=logit_p,
        deg_p=deg_p,
        mu_q=mu_q,
        lv_q=lv_q,
        mu_p=mu_p,
        lv_p=lv_p,
        p_true=p_true,
        lat=lat,
        pos=pos,
        vec=vec,
    )
    if target is not None:
        y, s, nu = target
        cond_s = model.condition(y, s, nu, b.lengths, b.angles, vec)
        o["p_s"], _ = model.normalised(y, s, nu, b.lengths, b.angles, vec)
        mu_s, lv_s = model.prior(ctx, cond_s)
        o["logit_s"], _ = model.decode(model.sample(mu_s, lv_s, stochastic), ctx, cond_s, pos, vec)
    return o


def losses(model, o, args, ramp):
    l_adj = adjacency_loss(o["logit_q"], o["adj_true"])
    l_deg = degree_loss(o["deg_q"], o["deg_true"])
    l_kl = gaussian_kl(o["mu_q"], o["lv_q"], o["mu_p"], o["lv_p"])
    l_adj_p = adjacency_loss(o["logit_p"], o["adj_true"])
    l_deg_p = degree_loss(o["deg_p"], o["deg_true"])
    total = (
        args.adj_weight * l_adj
        + args.degree_weight * l_deg
        + args.kl_weight * l_kl
        + args.prior_recon_weight * (args.adj_weight * l_adj_p + args.degree_weight * l_deg_p)
    )

    pos, vec, lat, c = o["pos"], o["vec"], o["lat"], o["p_true"]
    s_true = model.predict_properties(o["adj_true"], pos, vec, lat)
    s_rec = model.predict_properties(model.soft_adjacency(o["logit_q"]).detach(), pos, vec, lat)
    l_sur = property_loss(s_true, c, args.nu_weight) + property_loss(s_rec, c, args.nu_weight)
    total = total + args.sur_weight * l_sur

    l_prop = torch.zeros((), device=c.device)
    if ramp > 0:
        A_gen = model.soft_adjacency(o["logit_p"])
        l_prop = property_loss(
            model.predict_properties(A_gen, pos, vec, lat, frozen=True), c, args.nu_weight
        )
        if "logit_s" in o:
            A_s = model.soft_adjacency(o["logit_s"])
            l_prop = l_prop + property_loss(
                model.predict_properties(A_s, pos, vec, lat, frozen=True), o["p_s"], args.nu_weight
            )
        total = total + args.prop_weight * ramp * l_prop
    return total, {
        "adj": l_adj.item(),
        "degree": l_deg.item(),
        "kl": l_kl.item(),
        "adj_prior": l_adj_p.item(),
        "sur": l_sur.item(),
        "prop": l_prop.item(),
    }


def ramp_at(epoch, args):
    if epoch < args.prop_start:
        return 0.0
    return min(1.0, (epoch - args.prop_start + 1) / max(args.prop_ramp, 1))


@torch.no_grad()
def validate(model, loader, device, args, targets, limit=None):
    """Validation losses, F1/AP at the selection threshold, surrogate error and
    response to a different target (resp: 0 ignores it, 1 follows it)."""
    model.eval()
    sums = dict.fromkeys(LOSS_KEYS, 0.0)
    rows = {"posterior": [], "prior": []}
    sur, genp, resp_num, resp_den, sens = [], [], [], [], []
    n_seen = 0
    for i, b in enumerate(loader):
        if limit and i >= limit:
            break
        b = b.to(device)
        tgt = tuple(t.to(device) for t in targets[(i * 7919 + 1) % len(targets)])
        o = run_graph(model, b, stochastic=False, target=tgt)
        total, parts = losses(model, o, args, 1.0)
        sums["total"] += total.item()
        for k, v in parts.items():
            sums[k] += v
        truth = (o["adj_true"].cpu().numpy() > 0).astype(np.uint8)
        for mode, key in (("posterior", "logit_q"), ("prior", "logit_p")):
            prob = torch.sigmoid(o[key]).cpu().numpy()
            pred = (prob >= args.selection_threshold).astype(np.uint8)
            rows[mode].append(score_graph(pred, truth, prob))

        pos, vec, lat, c = o["pos"], o["vec"], o["lat"], o["p_true"]

        def S(A):
            return model.predict_properties(A, pos, vec, lat)

        A_own, A_s = model.soft_adjacency(o["logit_p"]), model.soft_adjacency(o["logit_s"])
        sur.append(property_loss(S(o["adj_true"]), c, args.nu_weight).item())
        genp.append(property_loss(S(A_own), c, args.nu_weight).item())
        resp_num.append(property_loss(S(A_s), o["p_s"], args.nu_weight).item())
        resp_den.append(property_loss(S(A_own), o["p_s"], args.nu_weight).item())
        off = ~torch.eye(A_own.size(0), dtype=torch.bool, device=device)
        sens.append(((A_s - A_own).abs()[off].mean() / A_own[off].mean().clamp_min(1e-9)).item())
        n_seen += 1
    m = {k: v / max(n_seen, 1) for k, v in sums.items()}
    for mode, r in rows.items():
        m[mode] = {k: float(np.nanmean([x[k] for x in r])) for k in r[0]}
    m["sur_err"] = float(np.mean(sur))
    m["gen_prop_err"] = float(np.mean(genp))
    m["resp"] = float(1.0 - np.mean(resp_num) / max(np.mean(resp_den), 1e-9))
    m["sens"] = float(np.mean(sens))
    return m


def check_lattice_convention(dataset, n=300):
    worst = 0.0
    for d in list(dataset)[:n]:
        frac = d.cart_coords.double() @ torch.linalg.inv(d.vector.double().reshape(3, 3))
        worst = max(worst, (frac - d.frac_coords.double()).abs().max().item())
    if worst > 1e-3:
        raise RuntimeError(
            f"cart @ inv(vector) differs from frac_coords by {worst:.2e}; "
            "use --node-features xyz"
        )
    types = torch.cat(
        [boundary_onehot(d.cart_coords, d.vector).argmax(1) for d in list(dataset)[:n]]
    )
    print(
        f"lattice check ok (max error {worst:.1e}); node types inner/face/edge/corner:",
        torch.bincount(types, minlength=4).tolist(),
    )


def parse_args():
    ap = argparse.ArgumentParser(description="Train PCLA-VGAE.")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output-dir", default="experiments")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay-start", type=int, default=30,
                    help="constant lr up to this epoch, then cosine decay to --lr-min at --epochs "
                         "(negative = constant lr throughout)")
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--train-size", type=int, default=8000)
    ap.add_argument("--valid-size", type=int, default=2000)
    ap.add_argument("--fusion", default="linear", choices=["concat", "linear", "nonlinear"])
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--knn-k", type=int, default=8)
    ap.add_argument("--node-features", default="xyz_boundary", choices=["xyz", "xyz_boundary"])
    ap.add_argument("--condition", default="both", choices=["both", "property", "lattice", "none"],
                    help="ablation: inputs of the condition encoder")
    ap.add_argument("--prior", default="learned", choices=["learned", "standard"],
                    help="ablation: standard = fixed N(0, I) prior")
    ap.add_argument("--no-degree-head", action="store_true",
                    help="ablation: no degree head; budget from the expected degree sum_j p_ij")
    ap.add_argument("--decoder", default="pairmp", choices=["mlp", "pairmp"],
                    help="pairmp = pair-update message-passing decoder (the model); mlp = MLP pair decoder (ablation)")
    ap.add_argument("--decoder-layers", type=int, default=3)
    ap.add_argument("--surrogate-hidden", type=int, default=64)
    ap.add_argument("--surrogate-layers", type=int, default=3)
    ap.add_argument("--adj-weight", type=float, default=1.0)
    ap.add_argument("--degree-weight", type=float, default=0.1)
    ap.add_argument("--kl-weight", type=float, default=0.01)
    ap.add_argument("--prior-recon-weight", type=float, default=0.5)
    ap.add_argument("--sur-weight", type=float, default=1.0)
    ap.add_argument("--prop-weight", type=float, default=0.0)
    ap.add_argument("--prop-start", type=int, default=4)
    ap.add_argument("--prop-ramp", type=int, default=4)
    ap.add_argument("--shuffle-frac", type=float, default=0.5)
    ap.add_argument("--nu-weight", type=float, default=0.5)
    ap.add_argument("--selection-threshold", type=float, default=0.970)
    ap.add_argument("--init-from", default=None,
                    help="start from the weights of this checkpoint (fine-tuning; epochs, optimizer and history start fresh)")
    ap.add_argument("--select-by", default="combined_ap_prop", choices=list(SELECT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--smoke-test", action="store_true", help="2 epochs on 50 train / 20 valid graphs"
    )
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-valid", type=int, default=500,
                    help="validation graphs per epoch for checkpoint selection (0 = all 2,000)")
    args = ap.parse_args()
    if args.smoke_test:
        args.epochs, args.prop_start, args.prop_ramp = 2, 2, 1
        args.limit_train = args.limit_train or 50
        args.limit_valid = 20
        args.run_name += "_smoke"
    if args.no_degree_head:
        args.degree_weight = 0.0
    return args


def lr_at(epoch, args):
    """Constant lr, or after --lr-decay-start a cosine decay reaching --lr-min at --epochs."""
    s = args.lr_decay_start
    if s is None or s < 0 or epoch <= s or args.epochs <= s:
        return args.lr
    t = (epoch - s) / (args.epochs - s)
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * t))


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    paths = {
        k: os.path.join(run_dir, f"{k}.{'json' if k in ('history', 'summary') else 'pt'}")
        for k in ("history", "best", "last", "summary")
    }
    for k, v in vars(args).items():
        print(f"{k:<22}: {v}")
    print(f"{'device':<22}: {device}")

    train_loader, valid_loader, _ = build_dataloaders(
        args.train_size, args.valid_size, batch_size=1, seed=args.seed
    )
    train_ds, valid_ds = train_loader.dataset, valid_loader.dataset
    d0 = train_ds[0]
    if args.node_features == "xyz_boundary":
        check_lattice_convention(train_ds)

    model_kwargs = dict(
        input_dim=int(d0.cart_coords.shape[-1]),
        property_dim=int(d0.young.numel() + d0.shear.numel() + d0.poisson.numel()),
        lattice_dim=int(d0.lengths.numel() + d0.angles.numel() + d0.vector.numel()),
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        fusion_type=args.fusion,
        knn_k=args.knn_k,
        node_features=args.node_features,
        surrogate_hidden=args.surrogate_hidden,
        surrogate_layers=args.surrogate_layers,
        condition=args.condition,
        prior=args.prior,
        degree_head=not args.no_degree_head,
        decoder=args.decoder,
        decoder_layers=args.decoder_layers,
    )
    model = PCLAVGAE(**model_kwargs)
    norm_info = model.normalizer.fit(train_ds)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = count_parameters(model)
    print(
        f"graphs train / valid: {len(train_loader)} / {len(valid_loader)}; "
        f"parameters {n_params:,} (surrogate {count_parameters(model.surrogate):,})"
    )

    train_targets = [(d.young, d.shear, d.poisson) for d in train_ds]
    valid_targets = [(d.young, d.shear, d.poisson) for d in valid_ds]
    config = {
        "model_type": "PCLAVGAE",
        **model_kwargs,
        **{
            k: getattr(args, k)
            for k in (
                "adj_weight",
                "degree_weight",
                "kl_weight",
                "prior_recon_weight",
                "sur_weight",
                "prop_weight",
                "prop_start",
                "prop_ramp",
                "shuffle_frac",
                "nu_weight",
                "seed",
                "train_size",
                "valid_size",
                "selection_threshold",
            )
        },
        "learning_rate": args.lr,
        "lr_decay_start": args.lr_decay_start,
        "lr_min": args.lr_min,
        "init_from": args.init_from,
        "batch_size": 1,
        "selection_metric": args.select_by,
        "num_parameters": n_params,
    }

    history, best_score, best_epoch, start_epoch = [], -np.inf, None, 1
    if args.resume and os.path.exists(paths["last"]):
        ck = torch.load(paths["last"], map_location=device)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        history, best_score, best_epoch = ck["history"], ck["best_score"], ck["best_epoch"]
        start_epoch = ck["epoch"] + 1
        print(f"resumed at epoch {start_epoch} (best {best_score:.4f} at epoch {best_epoch})")

    if args.init_from and start_epoch == 1:
        ck0 = torch.load(args.init_from, map_location=device)
        if ck0["config"].get("decoder", "mlp") != args.decoder:
            raise SystemExit(f"--init-from has decoder {ck0['config'].get('decoder', 'mlp')}, not {args.decoder}")
        model.load_state_dict(ck0["model_state_dict"])
        print(f"initialised from {args.init_from} (epoch {ck0.get('epoch')})")

    rng = random.Random(args.seed)
    eligible_from = args.prop_start + args.prop_ramp - 1
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        ramp = ramp_at(epoch, args)
        lr = lr_at(epoch, args)
        for g in optimizer.param_groups:
            g["lr"] = lr
        model.train()
        sums, n_train = dict.fromkeys(LOSS_KEYS, 0.0), 0
        for i, b in enumerate(train_loader):
            if args.limit_train and i >= args.limit_train:
                break
            b = b.to(device)
            tgt = None
            if ramp > 0 and rng.random() < args.shuffle_frac:
                tgt = tuple(t.to(device) for t in train_targets[rng.randrange(len(train_targets))])
            optimizer.zero_grad()
            total, parts = losses(model, run_graph(model, b, True, tgt), args, ramp)
            total.backward()
            optimizer.step()
            sums["total"] += total.item()
            for k, v in parts.items():
                sums[k] += v
            n_train += 1
        train = {k: v / max(n_train, 1) for k, v in sums.items()}
        row = {
            "epoch": epoch,
            "ramp": ramp,
            "lr": lr,
            **{f"train_{k}": v for k, v in train.items()},
            "time_train_s": round(time.time() - t0, 1),
        }

        val = validate(model, valid_loader, device, args, valid_targets, args.limit_valid)
        score = float(SELECT[args.select_by](val))
        row.update({f"val_{k}": v for k, v in val.items() if not isinstance(v, dict)})
        for mode in ("posterior", "prior"):
            row.update({f"val_{mode}_{k}": v for k, v in val[mode].items()})
        row["selection_score"] = score
        is_best = epoch >= eligible_from and score > best_score
        if is_best:
            best_score, best_epoch = score, epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "config": config,
                    "normalizer": norm_info,
                    "selection_threshold": args.selection_threshold,
                },
                paths["best"],
            )
        row["time_epoch_s"] = round(time.time() - t0, 1)
        history.append(row)
        with open(paths["history"], "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "config": config,
            },
            paths["last"],
        )
        eta = row["time_epoch_s"] * (args.epochs - epoch) / 60
        print(
            f"epoch {epoch:03d}/{args.epochs} | loss {train['total']:.3f}"
            f" | rec F1 {val['posterior']['positive_f1']:.3f} AP {val['posterior']['ap']:.3f}"
            f" | gen F1 {val['prior']['positive_f1']:.3f} AP {val['prior']['ap']:.3f}"
            f" | sur {val['sur_err']:.3f} resp {val['resp']:+.3f}"
            f" | {row['time_epoch_s']:.0f}s, eta {eta:.0f} min" + (" *" if is_best else ""),
            flush=True,
        )
        deadline = os.environ.get("RUN_DEADLINE")
        if deadline and time.time() > float(deadline) and epoch < args.epochs:
            print(f"deadline reached after epoch {epoch}: run again with --resume", flush=True)
            sys.exit(3)

    summary = {
        "run_name": args.run_name,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "selection_metric": args.select_by,
        "config": config,
        "normalizer": norm_info,
    }
    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"best epoch {best_epoch} ({args.select_by} = {best_score:.4f})")


if __name__ == "__main__":
    main()
