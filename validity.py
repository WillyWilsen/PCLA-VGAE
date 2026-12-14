"""MetamatBench graph validity of PCLA-VGAE structures on the test split.

    Conn, DR        MetamatBench definitions (connected; no node with degree <= 1)
    Conn_p, DR_p    the same after merging periodic node copies
    cons            periodic consistency of boundary struts
Node-only metrics (Peri., Sym.) depend on the given nodes, so they are reported
once. Rows: ground truth, kNN (k = 3, no learning), and the model in both modes
with the validation-selected decoder, with and without periodic tying and with
and without the connectivity repair.

Example
    python validity.py --checkpoint experiments/pcla_vgae_seed42/best.pt
"""

import argparse
import json
import os

import numpy as np
import torch

from data import build_dataloaders
from decoding import consistency, decode, group_info
from fe_metrics import knn_adj
from inference import decoder_settings
from metamatbench import central_symmetry, is_periodic_necessary_condition, validity_row
from model import load_checkpoint

MODES = {"rec": ("posterior", "reconstruction"), "gen": ("prior", "generation")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--knn-k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.checkpoint), "validity")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, ck = load_checkpoint(args.checkpoint, device)
    cfg = ck["config"]
    settings = {}
    for mode, (_, long) in MODES.items():
        settings[f"model:{mode}"] = decoder_settings(args.checkpoint, long, raw=True)
        settings[f"model:{mode}_periodic"] = decoder_settings(args.checkpoint, long)
    _, _, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"]
    )

    rows, node_rows = {}, []

    def add(k, r):
        rows.setdefault(k, []).append(r)

    with torch.no_grad():
        for i, b in enumerate(test_loader):
            if args.limit and i >= args.limit:
                break
            frac = b.frac_coords.numpy().astype(float)
            pos = b.cart_coords.numpy().astype(float)
            n = len(frac)
            iu = np.triu_indices(n, k=1)
            info = group_info(frac)
            gid = info[0]
            A = np.zeros((n, n), np.uint8)
            A[b.edge_index[0].numpy(), b.edge_index[1].numpy()] = 1
            y = (A | A.T)[iu]
            node_rows.append(
                {
                    "Peri": float(
                        is_periodic_necessary_condition(
                            pos, b.vector.numpy().reshape(3, 3).astype(float)
                        )
                    ),
                    "Sym": float(central_symmetry(pos)),
                }
            )
            add("gt", validity_row(y, n, frac, gid, y, consistency))
            add(
                "knn",
                validity_row(
                    knn_adj(pos, args.knn_k)[iu].astype(np.uint8), n, frac, gid, y, consistency
                ),
            )
            bd = b.to(device)
            for mode, (src, _) in MODES.items():
                out = model(
                    bd.cart_coords,
                    bd.edge_index,
                    bd.young,
                    bd.shear,
                    bd.poisson,
                    bd.lengths,
                    bd.angles,
                    bd.vector,
                    sample_latent=False,
                    z_source=src,
                )
                prob = torch.sigmoid(out[0]).cpu().numpy()
                s = np.maximum(prob, prob.T)[iu].astype(np.float32)
                deg = out[1].reshape(-1).cpu().numpy()
                for suffix in ("", "_periodic"):
                    p = settings[f"model:{mode}{suffix}"]
                    for repair in (True, False):
                        d = p["decoder"]
                        if not repair:
                            if not d.endswith("+repair"):
                                continue
                            d = d[: -len("+repair")]
                        pu = decode(
                            s, deg, n, gid, p["variant"], d, p["threshold"], p["alpha"], info
                        ).astype(np.uint8)
                        add(
                            f"model:{mode}{suffix}" + ("" if repair else "_norepair"),
                            validity_row(pu, n, frac, gid, y, consistency),
                        )
            if (i + 1) % 500 == 0:
                print(f"  {i + 1} graphs")

    summ = {k: {m: float(np.nanmean([r[m] for r in v])) for m in v[0]} for k, v in rows.items()}
    nodes = {m: float(np.mean([r[m] for r in node_rows])) for m in node_rows[0]}
    print(
        f"\n{len(node_rows)} test graphs; node-only metrics: "
        f"Peri {nodes['Peri']:.3f}  Sym {nodes['Sym']:.3f}"
    )
    hdr = (
        f"{'method':<30}{'Conn':>7}{'DR':>7}{'Conn_p':>8}{'DR_p':>7}{'cons':>7}"
        f"{'F1':>7}{'edge':>7}"
    )
    print(hdr + "\n" + "-" * len(hdr))
    for k, r in summ.items():
        print(
            f"{k:<30}{r['Conn']:>7.3f}{r['DR']:>7.3f}{r['Conn_p']:>8.3f}{r['DR_p']:>7.3f}"
            f"{r['cons']:>7.3f}{r['F1']:>7.3f}{r['edge_ratio']:>7.2f}"
        )
    with open(os.path.join(out_dir, "validity.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"n_graphs": len(node_rows), "node_only": nodes, "settings": settings, "methods": summ},
            f,
            indent=2,
        )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
