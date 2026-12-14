"""ByT5 edge predictor, the language-model part of the hybrid of Khanghah et al.
(ASME JCISE 25(2) 021003, 2025): a byte-level seq2seq model fine-tuned to map the
node list of a unit cell to its strut list.

Text format (paper: "x;y;z;;" per node):
    source  [condition prefix] + "x;y;z;;" per node; Cartesian coordinates divided
            by the longest lattice vector, times 1000, rounded to integers
    target  "i&j;;" per strut (i < j, node indices in source order)
Deviation from the paper: the target names node indices instead of repeating the
coordinates of both ends. With up to 480 nodes and 1008 struts per cell (the paper
used 15-node cells), coordinate pairs would need ~6 kB for the 95th percentile;
indices need ~2 kB and cannot point to a node that does not exist.

    --condition none        nodes only (as in the paper)
    --condition properties  "E:..;G:..;nu:..;L:a,b,c,al,be,ga||" before the nodes,
                            i.e. the same inputs as PCLA-VGAE generation

Example
    python baselines/byt5_edges.py train --run-name byt5_cond_seed42 --seed 42 --condition properties
    python baselines/byt5_edges.py predict --run-dir experiments/byt5_cond_seed42 --limit 500
"""

import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import build_dataloaders  # noqa: E402
from predictions import save_predictions  # noqa: E402

PAIR = re.compile(r"(\d+)&(\d+)")


def _num(x):
    return f"{float(x):.3g}"


def condition_text(d):
    E = ",".join(_num(v) for v in d.young.reshape(-1).tolist())
    G = ",".join(_num(v) for v in d.shear.reshape(-1).tolist())
    nu = ",".join(_num(v) for v in d.poisson.reshape(-1).tolist())
    L = ",".join(_num(v) for v in d.lengths.reshape(-1).tolist() + d.angles.reshape(-1).tolist())
    return f"E:{E};G:{G};nu:{nu};L:{L}||"


def source_text(d, condition):
    pos = d.cart_coords.numpy().astype(float)
    scale = np.linalg.norm(d.vector.numpy().reshape(3, 3), axis=1).max()
    q = np.rint(pos / max(scale, 1e-12) * 1000).astype(int)
    nodes = "".join(f"{a};{b};{c};;" for a, b, c in q)
    return (condition_text(d) if condition == "properties" else "") + nodes


def edge_pairs(d):
    ei = d.edge_index.numpy()
    p = np.sort(ei.T, 1)
    p = p[p[:, 0] != p[:, 1]]
    return np.unique(p, axis=0) if len(p) else np.zeros((0, 2), int)


def target_text(d):
    return "".join(f"{i}&{j};;" for i, j in edge_pairs(d))


def parse_pairs(text, n):
    pairs = [(int(a), int(b)) for a, b in PAIR.findall(text)]
    return np.array(
        [p for p in pairs if p[0] < n and p[1] < n and p[0] != p[1]], dtype=np.int64
    ).reshape(-1, 2)


class TextPairs(torch.utils.data.Dataset):
    def __init__(self, graphs, condition):
        self.items = [(source_text(d, condition), target_text(d)) for d in graphs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(tokenizer, max_source, max_target):
    def fn(batch):
        src, tgt = zip(*batch)
        enc = tokenizer(
            list(src), max_length=max_source, truncation=True, padding=True, return_tensors="pt"
        )
        lab = tokenizer(
            list(tgt), max_length=max_target, truncation=True, padding=True, return_tensors="pt"
        ).input_ids
        lab[lab == tokenizer.pad_token_id] = -100
        enc["labels"] = lab
        return enc

    return fn


def truncation_report(items, max_source, max_target):
    s = np.array([len(a.encode()) + 1 for a, _ in items])
    t = np.array([len(b.encode()) + 1 for _, b in items])
    return {
        "source_truncated": float(np.mean(s > max_source)),
        "target_truncated": float(np.mean(t > max_target)),
        "source_bytes_p95": float(np.percentile(s, 95)),
        "target_bytes_p95": float(np.percentile(t, 95)),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(cfg):
    return build_dataloaders(cfg["train_size"], cfg["valid_size"], 1, cfg["seed"])


@torch.no_grad()
def valid_loss(model, loader, device, dtype, limit_batches=None):
    model.eval()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if limit_batches and i >= limit_batches:
            break
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            total += model(**{k: v.to(device) for k, v in batch.items()}).loss.item()
        n += 1
    return total / max(n, 1)


TIMEOUT_EXIT = 3


def out_of_time():
    """True once the wall-clock deadline in RUN_DEADLINE (unix seconds) has passed."""
    d = os.environ.get("RUN_DEADLINE")
    return bool(d) and time.time() > float(d)


def train(args):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    run_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    cfg = {
        "model_type": "ByT5Edges",
        "base_model": args.base_model,
        "condition": args.condition,
        "seed": args.seed,
        "train_size": args.train_size,
        "valid_size": args.valid_size,
        "max_source": args.max_source,
        "max_target": args.max_target,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
    }
    train_loader, valid_loader, _ = load_split(cfg)
    tr_graphs = list(train_loader.dataset)[: args.limit or None]
    va_graphs = list(valid_loader.dataset)[: args.limit_valid or None]
    tr, va = TextPairs(tr_graphs, args.condition), TextPairs(va_graphs, args.condition)
    cfg["truncation_train"] = truncation_report(tr.items, args.max_source, args.max_target)
    print(f"train {len(tr)} / valid {len(va)} graphs; truncation {cfg['truncation_train']}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    last_dir = os.path.join(run_dir, "last")
    resume = args.resume and os.path.exists(os.path.join(run_dir, "state.pt"))
    model = AutoModelForSeq2SeqLM.from_pretrained(last_dir if resume else args.base_model)
    model.to(device)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    fn = collate(tokenizer, args.max_source, args.max_target)
    g = torch.Generator().manual_seed(args.seed)
    tr_loader = torch.utils.data.DataLoader(
        tr, batch_size=args.batch_size, shuffle=True, collate_fn=fn, generator=g
    )
    va_loader = torch.utils.data.DataLoader(va, batch_size=args.batch_size, collate_fn=fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps = args.epochs * len(tr_loader) // args.grad_accum
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
    state = {"epoch": 0, "step": 0, "run": 0.0, "n": 0, "best": float("inf"), "history": []}
    if resume:
        st = torch.load(os.path.join(run_dir, "state.pt"), map_location="cpu")
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        state = {"step": 0, "run": 0.0, "n": 0, **st["state"]}
        print(f"resumed after epoch {state['epoch']}, step {state['step']}")

    def checkpoint():
        model.save_pretrained(last_dir)
        tokenizer.save_pretrained(last_dir)
        torch.save(
            {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "state": state},
            os.path.join(run_dir, "state.pt"),
        )

    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        model.train()
        g.manual_seed(args.seed + epoch)
        skip = state["step"]
        t0, run, n = time.time(), state["run"], state["n"]
        last_save = time.time()
        optimizer.zero_grad()
        for step, batch in enumerate(tr_loader, 1):
            if step <= skip:
                continue
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                boundary = True
            else:
                boundary = False
            run, n = run + loss.item(), n + 1
            if boundary and step < len(tr_loader):
                timeout = out_of_time()
                if timeout or time.time() - last_save > 60 * args.save_every_min:
                    state.update(step=step, run=run, n=n)
                    checkpoint()
                    last_save = time.time()
                    print(f"  checkpoint epoch {epoch} step {step}/{len(tr_loader)}", flush=True)
                    if timeout:
                        print("deadline reached: stopping, run again with --resume", flush=True)
                        sys.exit(TIMEOUT_EXIT)
            if step % args.log_every == 0:
                print(
                    f"  epoch {epoch} step {step}/{len(tr_loader)} loss {run / n:.4f} "
                    f"({time.time() - t0:.0f}s)",
                    flush=True,
                )
        vl = valid_loss(model, va_loader, device, dtype)
        state["history"].append({"epoch": epoch, "train_loss": run / max(n, 1), "valid_loss": vl})
        if vl < state["best"]:
            state["best"] = vl
            model.save_pretrained(os.path.join(run_dir, "best"))
            tokenizer.save_pretrained(os.path.join(run_dir, "best"))
        state.update(epoch=epoch, step=0, run=0.0, n=0)
        checkpoint()
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {**cfg, "history": state["history"], "best_valid_loss": state["best"]}, f, indent=2
            )
        print(
            f"epoch {epoch}/{args.epochs} | train {run / max(n, 1):.4f} | valid {vl:.4f} | "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


@torch.no_grad()
def predict(args):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with open(os.path.join(args.run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model_dir = os.path.join(args.run_dir, "best")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    _, _, test_loader = load_split(cfg)
    test = list(test_loader.dataset)[: args.limit or None]
    texts = [source_text(d, cfg["condition"]) for d in test]
    order = np.argsort([len(t) for t in texts])
    out_dir = args.output_dir or os.path.join(args.run_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    partial = os.path.join(out_dir, "partial_outputs.json")
    done = {}
    if os.path.exists(partial):
        with open(partial, encoding="utf-8") as f:
            done = {int(k): v for k, v in json.load(f).items()}
        print(f"resuming prediction: {len(done)}/{len(test)} graphs already generated")
    outputs = [done.get(i, "") for i in range(len(test))]
    order = [int(i) for i in order if int(i) not in done]
    t0 = time.time()
    for k in range(0, len(order), args.batch_size):
        if out_of_time():
            with open(partial, "w", encoding="utf-8") as f:
                json.dump(done, f)
            print(f"deadline reached after {len(done)}/{len(test)} graphs: run predict again", flush=True)
            sys.exit(TIMEOUT_EXIT)
        idx = order[k : k + args.batch_size]
        enc = tokenizer(
            [texts[i] for i in idx],
            max_length=cfg["max_source"],
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens or cfg["max_target"],
            num_beams=args.num_beams,
            do_sample=False,
        )
        for i, text in zip(idx, tokenizer.batch_decode(gen, skip_special_tokens=True)):
            outputs[i] = done[int(i)] = text
        with open(partial, "w", encoding="utf-8") as f:
            json.dump(done, f)
        print(
            f"  {min(k + args.batch_size, len(order))}/{len(order)} " f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    pairs = [parse_pairs(t, d.num_nodes) for t, d in zip(outputs, test)]
    name = "byt5_cond" if cfg["condition"] == "properties" else "byt5_nodes"
    path = os.path.join(out_dir, f"{name}.npz")
    inputs = "nodes" + (", lattice, target properties" if cfg["condition"] == "properties" else "")
    save_predictions(
        path,
        range(len(test)),
        [d.num_nodes for d in test],
        pairs,
        method=f"ByT5 ({cfg['condition']})",
        task="generation",
        seed=cfg["seed"],
        base_model=cfg["base_model"],
        num_beams=args.num_beams,
        inputs=inputs,
    )
    with open(os.path.join(out_dir, f"{name}_outputs.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "truncation_test": truncation_report(
                    [(s, target_text(d)) for s, d in zip(texts, test)],
                    cfg["max_source"],
                    cfg["max_target"],
                ),
                "texts": outputs,
            },
            f,
        )
    os.remove(partial)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--run-name", required=True)
    t.add_argument("--output-dir", default="experiments")
    t.add_argument("--condition", choices=["none", "properties"], default="none")
    t.add_argument("--base-model", default="google/byt5-small")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--max-source", type=int, default=2560)
    t.add_argument("--max-target", type=int, default=2048)
    t.add_argument("--train-size", type=int, default=8000)
    t.add_argument("--valid-size", type=int, default=2000)
    t.add_argument("--limit", type=int, default=None, help="training graphs (quick check)")
    t.add_argument("--limit-valid", type=int, default=500)
    t.add_argument("--bf16", action="store_true", help="bfloat16 autocast (A100 / H100)")
    t.add_argument("--gradient-checkpointing", action="store_true")
    t.add_argument("--log-every", type=int, default=200)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--save-every-min", type=float, default=45, help="mid-epoch checkpoint interval")
    t.add_argument("--device", default=None)
    p = sub.add_parser("predict")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None)
    args = ap.parse_args()
    train(args) if args.command == "train" else predict(args)


if __name__ == "__main__":
    main()
