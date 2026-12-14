"""Topology of PCLA-VGAE predictions with threshold decoding, and condition tests.

Modes
    posterior           reconstruction (encoder sees the true graph)
    prior_mean          generation from nodes + condition
    prior_sample        generation with z sampled from the prior
    *_shuffle           condition (properties + lattice) of another graph
    *_shufprop          only the properties of another graph (own lattice)

Thresholds are chosen per mode on validation (max mean F1); shuffle modes reuse
the threshold of their base mode. Results are reported once on test.

Example
    python evaluate.py --checkpoint experiments/pcla_vgae_seed42/best.pt
"""

import argparse
import os

import numpy as np
import torch

from data import build_dataloaders
from model import load_checkpoint
from topology import THRESHOLDS, derangement, f1_per_threshold, metrics_from_pred, save

BASE_MODES = ["posterior", "prior_mean", "prior_sample"]
SHUFFLE_MODES = {
    "posterior_shuffle": "posterior",
    "prior_shuffle": "prior_mean",
    "posterior_shufprop": "posterior",
    "prior_shufprop": "prior_mean",
}
MODES = BASE_MODES + list(SHUFFLE_MODES)


@torch.no_grad()
def collect(model, loader, device, limit, seed):
    graphs = [b.to(device) for i, b in enumerate(loader) if not limit or i < limit]
    perm = derangement(len(graphs), seed)
    torch.manual_seed(seed)
    out = []
    for i, b in enumerate(graphs):
        other = graphs[perm[i]]
        iu = np.triu_indices(b.num_nodes, k=1)
        rec = {"n": b.num_nodes}
        for mode in MODES:
            if mode.endswith("_shufprop"):
                c = (other.young, other.shear, other.poisson, b.lengths, b.angles, b.vector)
            elif mode in SHUFFLE_MODES:
                c = (
                    other.young,
                    other.shear,
                    other.poisson,
                    other.lengths,
                    other.angles,
                    other.vector,
                )
            else:
                c = (b.young, b.shear, b.poisson, b.lengths, b.angles, b.vector)
            res = model(
                b.cart_coords,
                b.edge_index,
                *c,
                sample_latent=mode == "prior_sample",
                z_source="posterior" if mode.startswith("posterior") else "prior",
            )
            prob = torch.sigmoid(res[0]).cpu().numpy()
            rec[mode] = np.maximum(prob, prob.T)[iu].astype(np.float32)
            rec.setdefault("y", (res[5].cpu().numpy()[iu] > 0).astype(np.uint8))
        pos = b.cart_coords.cpu().numpy()
        rec["dist"] = np.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=1).astype(np.float32)
        out.append(rec)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(graphs)}")
    return out


def choose_thresholds(records):
    chosen = {}
    for mode in BASE_MODES:
        f1 = np.mean([f1_per_threshold(r[mode], r["y"]) for r in records], 0)
        k = int(np.argmax(f1))
        chosen[mode] = {"threshold": float(THRESHOLDS[k]), "valid_f1": float(f1[k])}
    for mode, base in SHUFFLE_MODES.items():
        chosen[mode] = {"threshold": chosen[base]["threshold"], "valid_f1": None}
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_checkpoint(args.checkpoint, device)
    cfg = ck["config"]
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    _, valid_loader, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"]
    )

    print("validation ...")
    valid = collect(model, valid_loader, device, args.limit, args.seed)
    chosen = choose_thresholds(valid)
    for m in BASE_MODES:
        print(
            f"  {m:<13} threshold {chosen[m]['threshold']:.3f}  "
            f"valid F1 {chosen[m]['valid_f1']:.4f}"
        )
    print("test ...")
    test = collect(model, test_loader, device, args.limit, args.seed)

    results, per_graph = {}, []
    for mode in MODES:
        thr = chosen[mode]["threshold"]
        rows = [metrics_from_pred((r[mode] >= thr).astype(np.uint8), r, mode) for r in test]
        results[mode] = {
            "threshold": thr,
            **{k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]},
        }
        per_graph += [{"graph": i, "mode": mode, **x} for i, x in enumerate(rows)]

    print(f"\ntest ({len(test)} graphs)")
    hdr = (
        f"{'mode':<20}{'thr':>6}{'P':>8}{'R':>8}{'F1':>8}{'AP':>8}{'AUC':>8}"
        f"{'conn':>7}{'iso':>7}{'len':>7}"
    )
    print(hdr + "\n" + "-" * len(hdr))
    for m, r in results.items():
        print(
            f"{m:<20}{r['threshold']:>6.3f}{r['precision']:>8.4f}{r['recall']:>8.4f}"
            f"{r['f1']:>8.4f}{r['ap']:>8.4f}{r['auc']:>8.4f}{r['connected']:>7.3f}"
            f"{r['isolated_rate']:>7.3f}{r['strut_length_ratio']:>7.3f}"
        )
    save(
        os.path.join(out_dir, "test_results.json"),
        os.path.join(out_dir, "test_per_graph.csv"),
        {
            "checkpoint": args.checkpoint,
            "epoch": ck.get("epoch"),
            "threshold_selection": "validation, max mean per-graph F1",
            "num_valid_graphs": len(valid),
            "num_test_graphs": len(test),
            "thresholds": chosen,
            "test": results,
        },
        per_graph,
    )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
