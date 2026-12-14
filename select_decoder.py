"""Choose the edge decoder on validation and report it once on test.

For reconstruction (posterior) and generation (prior_mean), every score variant
(raw, tie_mean, tie_max) and decoder in decoding.DECODERS is tried; the threshold
and the budget factor alpha are tuned on validation, and the (variant, decoder)
with the highest validation F1 is selected. Only decoders whose validation
structures are all connected and periodically consistent (connected = 1,
cons = 1) are eligible, for generation and reconstruction, so every decoded
structure is valid by construction.
    --reselect    re-apply the selection rule to an existing results.json
                  (no model run); then redo validity.py and export_predictions.py
    selected      best overall (used by every later step)
    selected_raw  best without periodic tying

Extra columns: cons = share of predicted boundary struts whose periodic copies
are all present (ground truth 1.000); struts = unique struts / ground truth.

Example
    python select_decoder.py --checkpoint experiments/pcla_vgae_seed42/best.pt
"""

import argparse
import json
import os

import numpy as np
import torch

from data import build_dataloaders
from decoding import ALPHAS, DECODERS, consistency, decode, group_info, tie
from model import load_checkpoint
from topology import THRESHOLDS, f1_per_threshold, metrics_from_pred, summarise

MODES = {"posterior": "posterior", "prior_mean": "prior"}
VARIANTS = ["raw", "tie_mean", "tie_max"]


@torch.no_grad()
def collect(model, loader, device, limit):
    recs = []
    for i, b in enumerate(loader):
        if limit and i >= limit:
            break
        b = b.to(device)
        n = b.num_nodes
        iu = np.triu_indices(n, k=1)
        info = group_info(b.frac_coords.cpu().numpy())
        r = {"n": n, "gid": info[0], "info": info}
        for mode, src in MODES.items():
            out = model(
                b.cart_coords,
                b.edge_index,
                b.young,
                b.shear,
                b.poisson,
                b.lengths,
                b.angles,
                b.vector,
                sample_latent=False,
                z_source=src,
            )
            prob = torch.sigmoid(out[0]).cpu().numpy()
            r[mode] = np.maximum(prob, prob.T)[iu].astype(np.float32)
            r["deg_" + mode] = out[1].reshape(-1).cpu().numpy()
            r.setdefault("y", (out[5].cpu().numpy()[iu] > 0).astype(np.uint8))
        pos = b.cart_coords.cpu().numpy()
        r["dist"] = np.linalg.norm(pos[iu[0]] - pos[iu[1]], axis=1).astype(np.float32)
        recs.append(r)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1} graphs")
    return recs


def metrics(p, r, mode):
    m = metrics_from_pred(p, r, mode)
    m["cons"] = consistency(p, r["gid"])
    G = r["gid"].max() + 1
    u_pred = (np.bincount(r["gid"], weights=p.astype(float), minlength=G) > 0).sum()
    u_true = (np.bincount(r["gid"], weights=r["y"].astype(float), minlength=G) > 0).sum()
    m["struts"] = u_pred / max(u_true, 1)
    return m


def run(recs, mode, variant, decoder, thr, alpha):
    return [
        metrics(
            decode(
                r[mode], r["deg_" + mode], r["n"], r["gid"], variant, decoder, thr, alpha, r["info"]
            ),
            r,
            mode,
        )
        for r in recs
    ]


def tune(recs, mode, variant):
    scores = [
        tie(r[mode], r["gid"], variant.split("_")[1]) if variant != "raw" else r[mode] for r in recs
    ]
    f1 = np.mean([f1_per_threshold(s, r["y"]) for s, r in zip(scores, recs)], 0)
    thr = float(THRESHOLDS[int(np.argmax(f1))])
    best = max(
        (np.mean([x["f1"] for x in run(recs, mode, variant, "budget+repair", thr, a)]), float(a))
        for a in ALPHAS
    )
    return thr, best[1]


def print_table(tab, title):
    print(f"\n{title}")
    hdr = (
        f"{'variant / decoder':<34}{'P':>7}{'R':>7}{'F1':>7}{'edge':>7}{'struts':>7}"
        f"{'len':>7}{'cons':>7}{'conn':>7}"
    )
    print(hdr + "\n" + "-" * len(hdr))
    for k, r in tab.items():
        print(
            f"{k:<34}{r['precision']:>7.3f}{r['recall']:>7.3f}{r['f1']:>7.3f}"
            f"{r['edge_ratio']:>7.3f}{r['struts']:>7.3f}{r['strut_length_ratio']:>7.3f}"
            f"{r['cons']:>7.3f}{r['connected']:>7.3f}"
        )


VALID_ONLY = {"prior_mean", "posterior"}
PROTOCOL = ("threshold, alpha, variant and decoder chosen on validation (max mean per-graph F1; "
            "only decoders with connected = 1 and cons = 1 on validation)")


def selection(val_tab, params, raw_only=False):
    sel = {}
    for mode, tab in val_tab.items():
        keys = [k for k in tab if not raw_only or k.startswith("raw /")]
        if mode in VALID_ONLY:
            ok = [k for k in keys if tab[k]["connected"] >= 1.0 and tab[k]["cons"] >= 1.0 - 1e-9]
            keys = ok or keys
        v, d = (x.strip() for x in max(keys, key=lambda k: tab[k]["f1"]).split("/"))
        sel[mode] = {"variant": v, "decoder": d, **params[f"{mode}/{v}"]}
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--reselect", action="store_true",
                    help="re-apply the selection rule to an existing results.json")
    args = ap.parse_args()

    if args.reselect:
        out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "decoder")
        path = os.path.join(out_dir, "results.json")
        res = json.load(open(path, encoding="utf-8"))
        old = res["selected"]
        res["selected"] = selection(res["validation"], res["params"])
        res["selected_raw"] = selection(res["validation"], res["params"], raw_only=True)
        res["protocol"] = PROTOCOL
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        for mode in MODES:
            k = f"{res['selected'][mode]['variant']} / {res['selected'][mode]['decoder']}"
            print(f"{mode}: {old[mode]['variant']} / {old[mode]['decoder']} -> {k}"
                  f" (test F1 {res['test'][mode][k]['f1']:.4f})")
        print("now redo: validity.py, export_predictions.py (and fe_selection.py)")
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck = load_checkpoint(args.checkpoint, device)
    cfg = ck["config"]
    out_dir = args.output_dir or os.path.join(os.path.dirname(args.checkpoint), "decoder")
    os.makedirs(out_dir, exist_ok=True)
    _, valid_loader, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"]
    )

    print("validation ...")
    valid = collect(model, valid_loader, device, args.limit)
    gt_cons = np.nanmean([consistency(r["y"], r["gid"]) for r in valid])
    print(f"periodic consistency of the ground truth: {gt_cons:.3f}")
    params, val_tab = {}, {}
    for mode in MODES:
        val_tab[mode] = {}
        for v in VARIANTS:
            thr, alpha = tune(valid, mode, v)
            params[f"{mode}/{v}"] = {"threshold": thr, "alpha": alpha}
            for d in DECODERS:
                val_tab[mode][f"{v} / {d}"] = summarise(run(valid, mode, v, d, thr, alpha))
    sel, sel_raw = selection(val_tab, params), selection(val_tab, params, raw_only=True)
    for mode in MODES:
        print_table(val_tab[mode], f"validation, {mode}; selected {sel[mode]}")
    del valid

    print("\ntest ...")
    test = collect(model, test_loader, device, args.limit)
    test_tab = {mode: {} for mode in MODES}
    for mode in MODES:
        for v in VARIANTS:
            p = params[f"{mode}/{v}"]
            for d in DECODERS:
                test_tab[mode][f"{v} / {d}"] = summarise(
                    run(test, mode, v, d, p["threshold"], p["alpha"])
                )
        print_table(test_tab[mode], f"test, {mode}")

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "checkpoint": args.checkpoint,
                "epoch": ck.get("epoch"),
                "protocol": PROTOCOL,
                "ground_truth_consistency": float(gt_cons),
                "params": params,
                "selected": sel,
                "selected_raw": sel_raw,
                "validation": val_tab,
                "test": test_tab,
                "num_test_graphs": len(test),
            },
            f,
            indent=2,
        )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
