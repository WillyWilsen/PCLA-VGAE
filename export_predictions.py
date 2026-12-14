"""Write PCLA-VGAE structures for the whole test split in the common format.

    <run>/predictions/pcla_vgae_rec.npz   reconstruction (sees the true graph)
    <run>/predictions/pcla_vgae_gen.npz   generation from nodes + lattice + target
Both use the decoder selected on validation (select_decoder.py).

Example
    python export_predictions.py --checkpoint experiments/pcla_vgae_seed42/best.pt
"""

import argparse
import os

import torch

from data import build_dataloaders
from inference import decode_with, decoder_settings, edge_probabilities
from model import load_checkpoint
from predictions import save_predictions, upper_pairs

TASKS = {"rec": "reconstruction", "gen": "generation"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_checkpoint(args.checkpoint, device)
    cfg = ck["config"]
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "predictions")
    os.makedirs(out_dir, exist_ok=True)
    settings = {t: decoder_settings(args.checkpoint, mode) for t, mode in TASKS.items()}
    _, _, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"]
    )

    index, sizes, pairs = [], [], {t: [] for t in TASKS}
    for i, d in enumerate(test_loader.dataset):
        if args.limit and i >= args.limit:
            break
        frac = d.frac_coords.numpy().astype(float)
        for t, mode in TASKS.items():
            prob, deg = edge_probabilities(model, d, device, mode)
            pairs[t].append(upper_pairs(decode_with(prob, deg, frac, settings[t])))
        index.append(i)
        sizes.append(d.num_nodes)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} graphs")
    for t, mode in TASKS.items():
        path = os.path.join(out_dir, f"pcla_vgae_{t}.npz")
        save_predictions(
            path,
            index,
            sizes,
            pairs[t],
            method=f"PCLA-VGAE ({mode})",
            task=mode,
            seed=cfg["seed"],
            checkpoint=args.checkpoint,
            decoder=settings[t],
            inputs="nodes, lattice, target properties" + (", true graph" if t == "rec" else ""),
        )
        print(f"saved {path}")


if __name__ == "__main__":
    main()
