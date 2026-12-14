"""Interactive 3D viewer (one HTML file) of PCLA-VGAE predictions on chosen samples,
with a toggle between reconstruction and generation. Each mode uses the decoder
selected on validation by select_decoder.py.

Example
    python make_viewer.py --checkpoint experiments/pcla_vgae_seed42/best.pt --indices 0 1 2 3315 6631
    python make_viewer.py --checkpoint experiments/pcla_vgae_seed42/best.pt --select best median worst --select-mode generation

The HTML loads three.js from a CDN once; --three-dir embeds local copies of
three.min.js and OrbitControls.js (three r147) for offline use.
"""

import argparse
import base64
import json
import os

import numpy as np
import torch

import visualize as V


def node_types_geom(frac, tol=1e-3):
    """0 corner, 1 edge, 2 face, 3 inner (from position on the cell boundary)."""
    frac = np.asarray(frac, dtype=float)
    on_b = (np.abs(frac) < tol) | (np.abs(frac - 1) < tol)
    k = on_b.sum(1)
    return np.select([k == 3, k == 2, k == 1], [0, 1, 2], 3)


def pack(grid):
    """Bool voxel grid -> base64 bitmask (C order, big-endian bits)."""
    return base64.b64encode(np.packbits(grid.ravel().astype(np.uint8)).tobytes()).decode()


def _pred_record(coords, truth, pred, L, res, radius_frac, decoder, thr):
    tp, fp, fn = V.edge_sets(pred, truth)
    m = V.metrics(pred, truth)
    vl = V.voxel_layers(coords, truth, pred, L, res, radius_frac)
    return {
        "decoder": decoder,
        "threshold": thr,
        "tp": [list(map(int, e)) for e in tp],
        "fp": [list(map(int, e)) for e in fp],
        "fn": [list(map(int, e)) for e in fn],
        "metrics": {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in m.items()},
        "len_ratio": round(
            V.strut_length(coords, pred) / max(V.strut_length(coords, truth), 1e-12), 4
        ),
        "vox": {k: pack(vl[k]) for k in ("pred", "tp", "fp", "fn")},
    }, vl


def sample_record(sid, name, coords, frac, truth, preds, L, props, res, radius_frac, mode_info):
    """
    preds: {mode: predicted adjacency}  (mode = reconstruction / generation)
    mode_info: {mode: {"decoder": ..., "threshold": ...}}
    """
    span = np.abs(L).sum(0).max()
    axes, _ = V.voxel_axes(coords, L, res, radius_frac * span)
    step = [float(a[1] - a[0]) if len(a) > 1 else float(span / res) for a in axes]
    out, vl = {}, None
    for mode, pred in preds.items():
        out[mode], vl = _pred_record(
            coords,
            truth,
            pred,
            L,
            res,
            radius_frac,
            mode_info[mode]["decoder"],
            mode_info[mode]["threshold"],
        )
    return {
        "id": sid,
        "name": name,
        "n": int(len(coords)),
        "coords": np.round(coords, 5).tolist(),
        "lattice": np.round(L, 5).tolist(),
        "ntype": node_types_geom(frac).tolist(),
        "props": {
            k: np.round(np.asarray(props[k], float).reshape(-1), 6).tolist()
            for k in ("young", "shear", "poisson", "lengths", "angles")
        },
        "voxel": {
            "shape": list(vl["gt"].shape),
            "origin": [float(a[0]) for a in axes],
            "step": step,
            "gt": pack(vl["gt"]),
        },
        "preds": out,
    }


def write_html(data, template_path, out_path, three_dir=None):
    html = open(template_path, encoding="utf-8").read()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("__DATA__", payload)

    if three_dir:
        for url, fname in [
            ("https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js", "three.min.js"),
            (
                "https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/"
                "controls/OrbitControls.js",
                "OrbitControls.js",
            ),
        ]:
            code = open(os.path.join(three_dir, fname), encoding="utf-8").read()
            html = html.replace(f'<script src="{url}"></script>', f"<script>{code}</script>")

    if not html.lstrip().lower().startswith("<!doctype"):
        html = (
            '<!doctype html>\n<html lang="en">\n<head>\n'
            '<meta charset="utf-8">\n<meta name="viewport" '
            'content="width=device-width, initial-scale=1, '
            'viewport-fit=cover">\n<style>body{margin:0}'
            "[hidden]{display:none!important}</style>\n</head>\n"
            "<body>\n" + html + "\n</body>\n</html>\n"
        )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    from data import build_dataloaders
    from inference import decoder_settings, load_model, predict

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--indices", type=int, nargs="*", default=None)
    ap.add_argument("--select", nargs="*", default=None, choices=["best", "median", "worst"])
    ap.add_argument("--random", type=int, default=0, help="add N random samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan-limit", type=int, default=2000)
    ap.add_argument(
        "--modes",
        nargs="*",
        default=["reconstruction", "generation"],
        choices=["reconstruction", "generation"],
    )
    ap.add_argument("--select-mode", default=None, choices=["reconstruction", "generation"])
    ap.add_argument("--voxel-res", type=int, default=40)
    ap.add_argument("--strut-radius", type=float, default=0.035)
    ap.add_argument(
        "--template",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer_template.html"),
    )
    ap.add_argument("--three-dir", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_model(args.checkpoint, device)
    cfg = ckpt["config"]
    modes = args.modes
    settings = {md: decoder_settings(args.checkpoint, md) for md in modes}
    mode_info = {
        md: {"decoder": f"{s['variant']} / {s['decoder']}", "threshold": s["threshold"]}
        for md, s in settings.items()
    }
    for md, s in settings.items():
        print(f"{md:<15} {s}")
    loaders = dict(
        zip(
            ["train", "valid", "test"],
            build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"]),
        )
    )
    dataset = loaders[args.split].dataset
    print(f"{args.split} split: {len(dataset)} graphs")

    def run(data, md):
        return predict(model, data, device, settings[md], md)

    chosen = list(args.indices or [])
    for i in chosen:
        if not 0 <= i < len(dataset):
            raise IndexError(f"index {i} outside the {args.split} split (0..{len(dataset) - 1})")
    if args.select:
        sm = args.select_mode or modes[0]
        n_scan = min(args.scan_limit, len(dataset))
        print(f"scanning {n_scan} graphs to rank by {sm} F1 ...")
        scores = [V.metrics(*run(dataset[i], sm)[:2])["f1"] for i in range(n_scan)]
        order = np.argsort(scores)
        pick = {
            "worst": int(order[0]),
            "median": int(order[len(order) // 2]),
            "best": int(order[-1]),
        }
        print(f"  F1 mean {np.mean(scores):.4f}, median {np.median(scores):.4f}")
        for s in args.select:
            print(f"  {s:<6}: index {pick[s]}  F1 {scores[pick[s]]:.4f}")
            chosen.append(pick[s])
    if args.random:
        chosen += (
            np.random.default_rng(args.seed)
            .choice(len(dataset), size=args.random, replace=False)
            .tolist()
        )
    chosen = list(dict.fromkeys(int(i) for i in chosen)) or [0, 1, 2]

    samples = []
    for idx in chosen:
        data = dataset[idx]
        preds, truth = {}, None
        for md in modes:
            preds[md], truth, _ = run(data, md)
        coords = data.cart_coords.cpu().numpy().astype(float)
        L = V.lattice_matrix(data.vector.cpu().numpy())
        if L is None:
            L = V.lattice_from_params(data.lengths.cpu().numpy(), data.angles.cpu().numpy())
        props = {
            k: getattr(data, k).cpu().numpy()
            for k in ("young", "shear", "poisson", "lengths", "angles")
        }
        rec = sample_record(
            idx,
            f"{args.split} #{idx}",
            coords,
            data.frac_coords.cpu().numpy(),
            truth,
            preds,
            L,
            props,
            args.voxel_res,
            args.strut_radius,
            mode_info,
        )
        samples.append(rec)
        print(
            f"  #{idx:<5d} N={rec['n']:3d}  "
            + "  ".join(f"{md} F1={rec['preds'][md]['metrics']['f1']:.3f}" for md in modes)
        )

    run_name = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    data = {
        "model": run_name,
        "epoch": int(ckpt.get("epoch", 0)),
        "split": args.split,
        "strut_radius": args.strut_radius,
        "modes": modes,
        "mode_info": mode_info,
        "samples": samples,
    }
    out = args.output or os.path.join(os.path.dirname(args.checkpoint), f"viewer_{args.split}.html")
    write_html(data, args.template, out, args.three_dir)
    print(f"viewer saved: {out} ({os.path.getsize(out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
