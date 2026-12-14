"""FE-based selection among candidate structures at a fixed node layout.

For every test graph (nodes, lattice and target properties are given):
    model_bestK        K PCLA-VGAE candidates: the generation decoded with K strut
                       budgets around the selected one (density) or K prior
                       samples z = mu + T * sigma * eps (prior); candidate 0 is
                       always the ordinary generation
    transfer_bestK     struts of the K training cells with the closest properties,
                       carried onto the test nodes (fe_search.transfer_edges)
    mix_bestK          K/2 model candidates + K/2 transfer candidates
    *_hybH             best of the first --hybrid-h candidates, then FE-guided
                       refinement up to H FE evaluations in total
    transfer_guided    transfer start, refinement moves ranked by the model's
                       edge probabilities
    retrieval_free     closest training cell with its own nodes and lattice
The best candidate is the one with the lowest FE objective (fe_search.objective)
against FE(ground truth). One FE evaluation = one distinct structure.

Outputs (<run>/fe_selection/)
    sample_fe.json, sample_fe_properties.npz, reference_fe.npz, fe_cache.pkl,
    budget_curve.png

--generator diffusion uses the edge-diffusion baseline as the candidate generator
(same candidate rules, so the two generators are compared at equal FE budget):
candidate 0 is its periodic-decoded 1-step prediction, the others the same p0
decoded with K strut budgets (density) or new noise draws (prior = resampling).
Decoding settings come from <run>/predictions/edge_diffusion_summary_k<S>.json.

Example
    python fe_selection.py --checkpoint experiments/pcla_vgae_seed42/best.pt --limit 500 --workers 6
    python fe_selection.py --generator diffusion --checkpoint experiments/ediff50_seed42/best.pt \
        --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz --workers 6
"""

import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

from fe_beam import FE_VERSION, lattice_matrix_std
from fe_metrics import MECH_FLOOR, fe_props, print_table, prop_errors, summarise, topo, upper_edges
from fe_search import adj_of, candidate_pool, map_nodes, objective, refine_one, transfer_edges

COLORS = {"model": "#2a78d6", "transfer": "#eb6834", "mix": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e4e3df", "#fcfcfb"


def density_alphas(K, alpha0, lo=0.4, hi=2.5):
    """K strut-budget factors on a geometric grid around alpha0, ordered so that
    every prefix is spread around alpha0 (the first one is alpha0)."""
    if K <= 1:
        return [alpha0]
    a = alpha0 * np.geomspace(lo, hi, K - 1)
    return [alpha0] + list(a[np.argsort(np.abs(np.log(a / alpha0)))])


def model_candidates(model, data, device, settings, K, temperature, seed, candidates):
    """K adjacencies (0 = generation) and the edge probabilities used to rank
    refinement moves."""
    import torch

    from decoding import decode_matrix

    frac = data.frac_coords.numpy().astype(float)
    b = data.to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    adjs, probs = [], []
    with torch.no_grad():
        cond = model.condition(b.young, b.shear, b.poisson, b.lengths, b.angles, b.vector)
        ctx = model.context(b.cart_coords, b.vector)
        mu, logvar = model.prior(ctx, cond)
        sd = torch.exp(0.5 * logvar)

        def forward(z):
            logits, deg = model.decode(z, ctx, cond, b.cart_coords, b.vector)
            return torch.sigmoid(logits).cpu().numpy(), deg.cpu().numpy().reshape(-1)

        def dec(prob, deg, alpha=None):
            if alpha is None:
                return decode_matrix(
                    prob,
                    deg,
                    frac,
                    settings["variant"],
                    settings["decoder"],
                    settings["threshold"],
                    settings["alpha"],
                )
            return decode_matrix(prob, deg, frac, settings["variant"], "budget+repair", alpha=alpha)

        prob0, deg0 = forward(mu)
        sym0 = np.maximum(prob0, prob0.T).astype(np.float32)
        adjs.append(dec(prob0, deg0))
        probs.append(sym0)
        alphas = iter(density_alphas(K, settings["alpha"])[1:])
        for k in range(1, K):
            if candidates == "density" or (candidates == "both" and k % 2 == 1):
                adjs.append(dec(prob0, deg0, alpha=next(alphas)))
                probs.append(sym0)
            else:
                eps = torch.randn(mu.shape, generator=g, device=device)
                prob, deg = forward(mu + temperature * sd * eps)
                adjs.append(dec(prob, deg))
                probs.append(np.maximum(prob, prob.T).astype(np.float32))
    return adjs, probs


def diffusion_candidates(model, data, device, settings, K, seed, candidates, sample_steps):
    """Edge-diffusion counterpart of model_candidates: p0 from a reverse chain of
    `sample_steps` steps; candidate 0 = periodic decoding with the tuned alpha."""
    import torch

    from decoding import decode_matrix

    frac = data.frac_coords.numpy().astype(float)
    b = data.clone().to(device)

    def chain(k):
        g = torch.Generator(device=device).manual_seed(seed + k)
        _, p0 = model.sample(b, g, sample_steps)
        return p0.cpu().numpy().astype(np.float32)

    def dec(p0, alpha, decoder="budget+dangle+repair"):
        return decode_matrix(p0, p0.sum(1), frac, "tie_mean", decoder, alpha=alpha)

    p00 = chain(0)
    adjs, probs = [dec(p00, settings["alpha"])], [p00]
    alphas = iter(density_alphas(K, settings["alpha"])[1:])
    for k in range(1, K):
        if candidates == "density" or (candidates == "both" and k % 2 == 1):
            adjs.append(dec(p00, next(alphas), "budget+repair"))
            probs.append(p00)
        else:
            p0 = chain(k)
            adjs.append(dec(p0, settings["alpha"]))
            probs.append(p0)
    return adjs, probs


def load_generator(args, device):
    """(model, config, settings, candidate function)."""
    if args.generator == "pcla":
        from inference import decoder_settings
        from model import load_checkpoint

        model, ck = load_checkpoint(args.checkpoint, device)
        settings = decoder_settings(args.checkpoint, "generation")

        def cands(d, K, seed):
            return model_candidates(model, d, device, settings, K, args.temperature, seed, args.candidates)

        return ck["config"], settings, cands
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("edge_diffusion", os.path.join(here, "baselines", "edge_diffusion.py"))
    ed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ed)
    model, cfg = ed.load(args.checkpoint, device)
    k = args.sample_steps
    summ = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "predictions",
                        f"edge_diffusion_summary{f'_k{k}' if k else ''}.json")
    with open(summ, encoding="utf-8") as fh:
        sm = json.load(fh)
    settings = {"variant": "tie_mean", "decoder": "budget+dangle+repair", "threshold": sm["threshold"],
                "alpha": sm["alpha"], "sample_steps": k, "summary": summ}

    def cands(d, K, seed):
        return diffusion_candidates(model, d, device, settings, K, seed, args.candidates, k)

    return cfg, settings, cands


def graph_inputs(d):
    return (
        d.frac_coords.numpy().astype(float),
        d.edge_index.numpy().T,
        d.lengths.reshape(-1).numpy().astype(float),
        d.angles.reshape(-1).numpy().astype(float),
    )


def label_vector(d):
    return np.r_[
        d.young.reshape(-1).numpy(), d.shear.reshape(-1).numpy(), d.poisson.reshape(-1).numpy()
    ].astype(float)


def reference_fe(train, test, n, Tz, mu, sd, prop_vec, workers, path, seed):
    """FE(ground truth) (= target), dataset labels, calibrated mask (FE(gt) within
    1.2 % of the labels) and free retrieval for the first n test graphs; cached in
    `path` together with the split seed."""
    if os.path.exists(path):
        z = np.load(path)
        ver = int(z["fe_version"]) if "fe_version" in z.files else 1
        if int(z["seed"]) == int(seed) and len(z["gt"]) >= n and ver == FE_VERSION:
            print(f"reference FE loaded from {path}")
            return {k: z[k][:n] for k in ("gt", "labels", "calibrated", "retrieval")}
        print(f"{path}: other seed, too few graphs or old solver (v{ver}); recomputing")
    t0 = time.time()
    jobs_gt, jobs_rt = [], []
    for i in range(n):
        d = test[i]
        jobs_gt.append(graph_inputs(d))
        j = int(np.argmin((((prop_vec(d) - mu) / sd - Tz) ** 2).sum(1)))
        jobs_rt.append(graph_inputs(train[j]))
    labels = np.array([label_vector(test[i]) for i in range(n)])
    with Pool(workers) as pool:
        gt = np.array(pool.map(fe_props, jobs_gt, chunksize=8))
        rt = np.array(pool.map(fe_props, jobs_rt, chunksize=8))
    with np.errstate(all="ignore"):
        cal = (
            np.abs(
                np.log10(np.maximum(gt[:, :6], MECH_FLOOR) / np.maximum(labels[:, :6], MECH_FLOOR))
            )
            < 0.005
        ).all(1)
    np.savez_compressed(path, gt=gt, labels=labels, calibrated=cal, retrieval=rt, seed=seed,
                        fe_version=FE_VERSION)
    print(
        f"reference FE for {n} test graphs (split seed {seed}): {time.time() - t0:.0f}s; "
        f"calibrated {cal.mean():.1%}"
    )
    return {"gt": gt, "labels": labels, "calibrated": cal, "retrieval": rt}


def _hybrid(frac, lengths, angles, adjs, J, scores, target, hyb_h, totals, n_cand):
    out = {}
    for T in totals:
        h = min(hyb_h, len(J))
        if T <= h:
            continue
        i0 = int(np.argmin(J[:h]))
        r = refine_one((frac, lengths, angles, adjs[i0], scores(i0), target, T - h + 1, n_cand))
        out[T] = (r["p_end"], r["adj"], r["flips"])
    return out


def run_graph(job):
    frac, lengths, angles, target, cands, budgets, hyb_h, totals, n_cand = job
    x = frac @ lattice_matrix_std(lengths, angles)
    neg_dist = -np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)).astype(np.float32)
    out = {}
    for name, (adjs, scores) in cands.items():
        cache, P, J = {}, [], []
        for A in adjs:
            key = upper_edges(A).tobytes()
            if key not in cache:
                p = fe_props((frac, upper_edges(A), lengths, angles))
                cache[key] = (p, objective(p, target))
            P.append(cache[key][0])
            J.append(cache[key][1])
        P, J = np.array(P), np.array(J)
        best = {k: int(np.argmin(J[:k])) for k in budgets}
        out[name] = {
            "best": {k: (P[i], i) for k, i in best.items()},
            "unique": len(cache),
            "P": P,
            "J": J,
            "adj_best": {k: adjs[i] for k, i in best.items()},
            "hybrid": _hybrid(
                frac,
                lengths,
                angles,
                adjs,
                J,
                (lambda i: scores[i]) if scores is not None else (lambda i: neg_dist),
                target,
                hyb_h,
                totals,
                n_cand,
            ),
        }
    if "model" in cands and "transfer" in cands:
        mean_prob = np.mean(cands["model"][1], axis=0)
        out["guided"] = {
            "hybrid": _hybrid(
                frac,
                lengths,
                angles,
                cands["transfer"][0],
                out["transfer"]["J"],
                lambda i: mean_prob,
                target,
                hyb_h,
                totals,
                n_cand,
            )
        }
    return out


def plot(curves, points, ref_lines, out_png, n):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for name, (xs, ys) in curves.items():
        label = "½ model + ½ transfer, best-of-K" if name == "mix" else f"{name}, best-of-K"
        ax.plot(
            xs,
            ys,
            color=COLORS[name],
            lw=2,
            marker="o",
            ms=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=label,
        )
    for label, (x, y, name, marker) in points.items():
        ax.plot(
            [x],
            [y],
            marker=marker,
            ms=9,
            color=COLORS.get(name, MUTED),
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            ls="none",
            label=label,
        )
    for label, y in ref_lines.items():
        ax.axhline(y, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(
            0.01,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            va="bottom",
            fontsize=8.5,
            color=MUTED,
        )
    ax.set_xscale("log")
    ax.set_xlabel("beam-FE evaluations per graph (log scale)", color=INK)
    ax.set_ylabel("median error of E (factor)", color=INK)
    ax.set_title(
        f"Error vs FE budget, fixed node layout ({n} test graphs)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.margins(x=0.08)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, facecolor=SURFACE)
    plt.close(fig)


def tables(outs, truths, val, budgets, totals, hyb_h):
    """Property arrays, topology rows and bookkeeping per method."""
    props, topo_rows, extra, methods = {"gt": val["gt"]}, {}, {}, []
    for name in ("model", "transfer"):
        for k in budgets:
            m = f"{name}_best{k}"
            props[m] = np.array([o[name]["best"][k][0] for o in outs])
            topo_rows[m] = [topo(o[name]["adj_best"][k], *truths[i]) for i, o in enumerate(outs)]
            extra[m] = {
                "fe_evals": k,
                "mean_pick_index": float(np.mean([o[name]["best"][k][1] for o in outs])),
            }
            methods.append(m)
        extra[f"{name}_best{budgets[-1]}"]["mean_unique_structures"] = float(
            np.mean([o[name]["unique"] for o in outs])
        )
        for T in totals:
            if T > hyb_h:
                m = f"{name}_hyb{T}"
                props[m] = np.array([o[name]["hybrid"][T][0] for o in outs])
                topo_rows[m] = [
                    topo(o[name]["hybrid"][T][1], *truths[i]) for i, o in enumerate(outs)
                ]
                extra[m] = {
                    "fe_evals": T,
                    "mean_flips": float(np.mean([o[name]["hybrid"][T][2] for o in outs])),
                }
                methods.append(m)
    for k in budgets:
        if k < 2:
            continue
        kv = (k + 1) // 2
        rows = []
        for o in outs:
            Jv, Jt = o["model"]["J"][:kv], o["transfer"]["J"][: k - kv]
            iv, it = int(np.argmin(Jv)), int(np.argmin(Jt))
            rows.append(o["model"]["P"][iv] if Jv[iv] <= Jt[it] else o["transfer"]["P"][it])
        props[f"mix_best{k}"] = np.array(rows)
        extra[f"mix_best{k}"] = {"fe_evals": k}
        methods.append(f"mix_best{k}")
    for T in totals:
        if T > hyb_h and "guided" in outs[0]:
            m = f"transfer_guided_hyb{T}"
            props[m] = np.array([o["guided"]["hybrid"][T][0] for o in outs])
            topo_rows[m] = [
                topo(o["guided"]["hybrid"][T][1], *truths[i]) for i, o in enumerate(outs)
            ]
            extra[m] = {
                "fe_evals": T,
                "mean_flips": float(np.mean([o["guided"]["hybrid"][T][2] for o in outs])),
            }
            methods.append(m)
    props["retrieval_free"] = val["retrieval"]
    methods.append("retrieval_free")
    return props, topo_rows, extra, methods


def report(res, props, methods, budgets, totals, hyb_h, n, K, out_dir):
    gt = props["gt"]
    print("\nmedian error of E (factor) by FE evaluations per graph")
    for m in methods:
        print(
            f"  {m:<24} FE={str(res[m].get('fe_evals', 1)):>5}  "
            f"×{10 ** res[m]['median_logerr_E']:.2f}   "
            f"R2(E,G)={res[m]['R2_vs_FEgt']['mean_EG']:.2f}"
        )
    for name in ("model", "transfer"):
        print(
            f"  {name}: {res[f'{name}_best{budgets[-1]}']['mean_unique_structures']:.1f} "
            f"distinct structures among {K} candidates"
        )
    h2h = {}
    for k in budgets:
        e_m = np.array(
            [prop_errors(props[f"model_best{k}"][i], gt[i])["logerr_E"] for i in range(n)]
        )
        e_t = np.array(
            [prop_errors(props[f"transfer_best{k}"][i], gt[i])["logerr_E"] for i in range(n)]
        )
        h2h[k] = float((e_m < e_t).mean())
        print(f"  K={k:<3} model better than transfer in {100 * h2h[k]:.1f} % of graphs")

    def fx(m):
        return 10 ** res[m]["median_logerr_E"]

    curves = {nm: (budgets, [fx(f"{nm}_best{k}") for k in budgets]) for nm in ("model", "transfer")}
    kb = [k for k in budgets if k >= 2]
    if kb:
        curves["mix"] = (kb, [fx(f"mix_best{k}") for k in kb])
    points = {}
    for T in totals:
        if T > hyb_h:
            points[f"model hybrid ({T})"] = (T, fx(f"model_hyb{T}"), "model", "D")
            points[f"transfer hybrid ({T})"] = (T, fx(f"transfer_hyb{T}"), "transfer", "D")
            if f"transfer_guided_hyb{T}" in res:
                points[f"transfer + model-guided ({T})"] = (
                    T,
                    fx(f"transfer_guided_hyb{T}"),
                    "mix",
                    "^",
                )
    plot(
        curves,
        points,
        {"retrieval, free geometry (not a fixed layout)": fx("retrieval_free")},
        os.path.join(out_dir, "budget_curve.png"),
        n,
    )
    return h2h


def main():
    import torch

    from data import build_dataloaders

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--generator", default="pcla", choices=["pcla", "diffusion"],
                    help="candidate generator: PCLA-VGAE checkpoint or edge-diffusion checkpoint")
    ap.add_argument("--sample-steps", type=int, default=1, help="diffusion: sampling steps")
    ap.add_argument("--reference", default=None,
                    help="reuse a reference_fe.npz (FE of the ground truth) of the same split seed")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--budgets", type=int, nargs="+", default=[1, 5, 20, 50])
    ap.add_argument("--candidates", default="density", choices=["prior", "density", "both"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--hybrid-h", type=int, default=20)
    ap.add_argument("--hybrid-totals", type=int, nargs="*", default=[200])
    ap.add_argument("--n-cand", type=int, default=10)
    ap.add_argument("--count-tol", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--from-cache",
        action="store_true",
        help="rebuild the tables from fe_cache.pkl without new FE",
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, settings, gen_candidates = load_generator(args, device)
    print(f"generator {args.generator}; generation decoder: {settings}; candidates: {args.candidates}")
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "fe_selection"
    )
    os.makedirs(out_dir, exist_ok=True)
    ref_path = os.path.join(out_dir, "reference_fe.npz")
    if args.reference and not os.path.exists(ref_path):
        import shutil

        shutil.copy(args.reference, ref_path)

    train_loader, _, test_loader = build_dataloaders(
        cfg["train_size"], cfg["valid_size"], batch_size=1, seed=cfg["seed"]
    )
    train, test = list(train_loader.dataset), test_loader.dataset
    n = min(args.limit, len(test))
    K = max(args.budgets + [args.hybrid_h])
    budgets = sorted(set(args.budgets))

    def prop_vec(d):
        p = label_vector(d)
        p[:6] = np.log10(np.maximum(p[:6], 1e-12))
        return p

    T = np.stack([prop_vec(d) for d in train])
    mu, sd = T.mean(0), T.std(0) + 1e-9
    Tz = (T - mu) / sd
    tr_frac = [d.frac_coords.numpy().astype(float) for d in train]
    tr_n = np.array([len(f) for f in tr_frac])
    val = reference_fe(
        train,
        test,
        n,
        Tz,
        mu,
        sd,
        prop_vec,
        args.workers,
        os.path.join(out_dir, "reference_fe.npz"),
        cfg["seed"],
    )

    cache_path = os.path.join(out_dir, "fe_cache.pkl")
    if args.from_cache:
        with open(cache_path, "rb") as fh:
            outs = pickle.load(fh)
        n = len(outs)
        print(f"loaded {n} graphs from {cache_path}")
    else:
        t0, jobs = time.time(), []
        for i in range(n):
            d = test[i]
            frac, _, lengths, angles = graph_inputs(d)
            if args.generator == "pcla":
                m_adj, m_prob = gen_candidates(d, K, args.seed * 100003 + i)
            else:
                # same noise seed as the test prediction of edge_diffusion.py (sample 0)
                m_adj, m_prob = gen_candidates(d, K, cfg["seed"] * 1_000_003 + i * 101 + args.seed * 7919)
            dist = ((Tz - (prop_vec(d) - mu) / sd) ** 2).sum(1)
            top = candidate_pool(dist, tr_n, len(frac), args.count_tol, K)
            Lt = lattice_matrix_std(lengths, angles)
            t_adj = [
                transfer_edges(
                    train[j].edge_index.numpy(), map_nodes(tr_frac[j], frac, Lt)[0], len(frac)
                )
                for j in top
            ]
            jobs.append(
                (
                    frac,
                    lengths,
                    angles,
                    val["gt"][i],
                    {"model": (m_adj, m_prob), "transfer": (t_adj, None)},
                    budgets,
                    args.hybrid_h,
                    args.hybrid_totals,
                    args.n_cand,
                )
            )
            if (i + 1) % 100 == 0:
                print(f"  candidates {i + 1}/{n} ({time.time() - t0:.0f}s)")
        t0, outs = time.time(), []
        with Pool(args.workers) as pool:
            for r in pool.imap(run_graph, jobs, chunksize=1):
                outs.append(r)
                if len(outs) % 50 == 0:
                    print(f"  FE {len(outs)}/{n} ({time.time() - t0:.0f}s)")
        with open(cache_path, "wb") as fh:
            pickle.dump(outs, fh)
        print(f"FE done in {time.time() - t0:.0f}s; cached in {cache_path}")

    val = {k: v[:n] for k, v in val.items()}
    truths = [(adj_of(test[i]), test[i].cart_coords.numpy().astype(float)) for i in range(n)]
    props, topo_rows, extra, methods = tables(
        outs, truths, val, budgets, args.hybrid_totals, args.hybrid_h
    )
    res = summarise(methods, props, val["labels"], val["calibrated"], topo_rows)
    for m, e in extra.items():
        res[m].update(e)
    print_table(res, n, int(val["calibrated"].sum()))
    h2h = report(res, props, methods, budgets, args.hybrid_totals, args.hybrid_h, n, K, out_dir)

    with open(os.path.join(out_dir, "sample_fe.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "checkpoint": args.checkpoint,
                "generator": args.generator,
                "num_test_graphs": n,
                "decoder": settings,
                "temperature": args.temperature,
                "budgets": budgets,
                "candidates": args.candidates,
                "hybrid_h": args.hybrid_h,
                "hybrid_totals": args.hybrid_totals,
                "n_cand": args.n_cand,
                "model_better_than_transfer_fraction": h2h,
                "results": res,
            },
            fh,
            indent=2,
        )
    np.savez_compressed(
        os.path.join(out_dir, "sample_fe_properties.npz"),
        labels=val["labels"],
        calibrated=val["calibrated"],
        **props,
    )
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
