"""compare_byte/train_byte.py (boxes_proto) with the efficiency measurements of GCP_PLAN.md.
Training, data order, schedule and evaluation are unchanged. Added: peak VRAM (training and evaluation apart),
a throughput trace every 100 steps, evaluation time, and an optional torch.compile of each block (--compile 1).
usage: BOXES_ROOT=/path/boxes python3 train_byte_eff.py --model Byte1_w512x10 --amp bf16 --train-bytes 300000000
       --length 3456 --batch 16 --micro 16 --lr 1e-3 --seed 7 --device cuda --eval-context 864 --eval-batch 2
       --evals 12 --data data_v4 --out out --tag eff"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("BOXES_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from boxes.blocks import rope_tables  # noqa: E402
from boxes.data import load_corpus, make_batch, train_windows, Sampler  # noqa: E402
from boxes.model import HierByteLM, tiny, nll_sum, N_OUT  # noqa: E402
from train import evaluate, lr_at  # noqa: E402  (experiments/train.py, read-only)

LN2 = math.log(2.0)


def byte1_forward(m: HierByteLM, symbols: torch.Tensor, recompute: bool) -> torch.Tensor:
    assert len(m.cfg.levels) == 1 and m.cfg.levels[0].group == 1
    B, L = symbols.shape
    g0 = m.cfg.levels[0]
    x = m.in_proj[0](m.embed(symbols))
    x = m._shift_right(x, m.bos[0])
    rope = rope_tables(L, g0.width // g0.heads, m.cfg.rope_theta, symbols.device)
    for blk in m.stacks[0].blocks:
        x = checkpoint(blk, x, rope, use_reentrant=False) if recompute and torch.is_grad_enabled() else blk(x, rope)
    return m.head(m.stacks[0].norm(x))


def peaks(device):
    if device.type != "cuda":
        return [0, 0]
    torch.cuda.synchronize()
    return [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]


def reset(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Byte1")
    ap.add_argument("--amp", choices=["", "bf16"], default="")
    ap.add_argument("--train-bytes", type=int, default=30_000_000)
    ap.add_argument("--length", type=int, default=27 * 128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--recompute", type=int, default=0)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--data-seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-context", type=int, default=27 * 32)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--evals", type=int, default=6)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--check", default="", help="only score this saved .pt (state_dict) and exit")
    ap.add_argument("--out", default="out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--data", default="data_v4")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data_root = ROOT / args.data
    docs = load_corpus(data_root)
    seen_path = data_root / "val_seen.npz"
    seen = dict(np.load(seen_path)) if seen_path.exists() else None
    manifest_sha = json.loads((data_root / "manifest.json").read_text()).get("manifest_sha256")
    if args.model == "Byte1_w512x10":  # byte_memory/sizes_30m.byte1_30m(), written out to avoid importing the RM models
        from boxes.model import Config, Level
        cfg = Config(name="Byte1_w512x10", levels=[Level(1, 512, 10, 8, 1280)], max_global_pos=13824)
        # train_byte.py reads the config through byte1_30m(), which builds and initializes a whole model first.
        # Build (and drop) one here too, so the random numbers, and the initial weights of each seed, are the same.
        HierByteLM(cfg)
    elif re.fullmatch(r"Byte1_w\d+x\d+", args.model):
        from boxes.model import Config, Level
        w, n = map(int, re.fullmatch(r"Byte1_w(\d+)x(\d+)", args.model).groups())
        cfg = Config(name=args.model, levels=[Level(1, w, n, w // 64, w * 5 // 2)], max_global_pos=13824)
    else:
        cfg = tiny(args.model)
    model = HierByteLM(cfg).to(device)
    if args.check:
        model.load_state_dict(torch.load(args.check, map_location=device)["state_dict"])
        t0 = time.perf_counter()
        ev = evaluate(model, docs, args.length, args.eval_context, device, batch=args.eval_batch, seen=seen)
        print(json.dumps(dict(check=args.check, bpb=ev["bpb"], bpb_unseen=ev.get("bpb_unseen"), eval_s=time.perf_counter() - t0)), flush=True)
        return
    nd = model.no_decay_params()
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in nd], "weight_decay": 0.1},
        {"params": [p for p in model.parameters() if id(p) in nd], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    if args.compile:  # same parameters, compiled block forward (the optimizer already holds them)
        blocks = model.stacks[0].blocks
        for i in range(len(blocks)):
            blocks[i] = torch.compile(blocks[i])
    wins = train_windows(docs, args.length)
    sampler = Sampler(wins, args.data_seed)

    if args.bench:
        total_steps = args.bench
    else:
        probe = Sampler(wins, args.data_seed)
        scored, total_steps = 0, 0
        while scored < args.train_bytes:
            ws = probe.next(args.batch)
            scored += sum((w.end - w.start) + (1 if w.end == len(docs[w.doc_idx].data) and w.end - w.start < args.length else 0) for w in ws)
            total_steps += 1
    eval_at = {round(total_steps * (k + 1) / args.evals) for k in range(args.evals)} if not args.bench else set()

    env = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
           "device": str(device), "data": args.data, "manifest_sha256": manifest_sha,
           "val_seen_mask": seen is not None, "amp": args.amp or "fp32"}
    if device.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(0), tf32=False, cuda=torch.version.cuda)
    log = {"model": args.model, "params": model.num_params(), "config": cfg.to_dict(), "args": vars(args),
           "env": env, "total_steps": total_steps, "evals": [], "trace": []}
    print(f"{args.model}: params={model.num_params():,} steps={total_steps} {json.dumps(env)}", flush=True)

    def amp_ctx():
        return torch.autocast(device.type, dtype=torch.bfloat16) if args.amp == "bf16" else contextlib.nullcontext()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    model.train()
    train_time, scored_total = 0.0, 0
    peak_train, peak_eval = [0, 0], [0, 0]
    reset(device)
    for step in range(total_steps):
        ws = sampler.next(args.batch)
        sym, valid, loss_mask, _, _ = make_batch(docs, ws, args.length)
        sym, loss_mask = sym.to(device), loss_mask.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, args.lr)
        count = loss_mask.sum()
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for i in range(0, sym.shape[0], args.micro):
            sl = slice(i, i + args.micro)
            with amp_ctx():
                logits = byte1_forward(model, sym[sl], bool(args.recompute))
                part = nll_sum(logits, sym[sl], loss_mask[sl]) / count
            part.backward()
            loss = loss + part.detach()
            del logits, part
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.perf_counter() - t0
        scored_total += int(count)
        if step % (20 if args.bench else 100) == 0 or step + 1 == total_steps:
            log["trace"].append([step + 1, scored_total, train_time, loss.item() / LN2])
            print(f"step {step:5d} bpb~{loss.item() / LN2:.3f} {scored_total / train_time:,.0f} B/s peak {peaks(device)}", flush=True)
        if step + 1 in eval_at:
            peak_train = [max(x, y) for x, y in zip(peak_train, peaks(device))]
            reset(device)
            e0 = time.perf_counter()
            ev = evaluate(model, docs, args.length, args.eval_context, device, batch=args.eval_batch, seen=seen)
            ev.update(step=step + 1, train_bytes=scored_total, train_time_s=train_time, eval_s=time.perf_counter() - e0)
            peak_eval = [max(x, y) for x, y in zip(peak_eval, peaks(device))]
            reset(device)
            log["evals"].append(ev)
            print(f"  eval step {step + 1}: bpb {ev['bpb']:.4f} unseen {ev.get('bpb_unseen', float('nan')):.4f} train {train_time:.0f}s", flush=True)
            (out / f"{tag}.json").write_text(json.dumps(log, indent=1))
    peak_train = [max(x, y) for x, y in zip(peak_train, peaks(device))]
    log.update(train_time_s=train_time, train_scored_bytes=scored_total, train_bytes_per_s=scored_total / train_time,
               peak_train=peak_train, peak_eval=peak_eval)
    if not args.bench:
        state = {k.replace("_orig_mod.", ""): v for k, v in model.state_dict().items()}
        torch.save({"config": cfg.to_dict(), "state_dict": state, "args": vars(args)}, out / f"{tag}.pt")
    (out / f"{tag}.json").write_text(json.dumps(log, indent=1))
    print(f"done {tag}: {log['train_bytes_per_s']:,.0f} B/s peak {peak_train}" +
          (f" final unseen {log['evals'][-1]['bpb_unseen']:.4f}" if log["evals"] else ""), flush=True)


if __name__ == "__main__":
    main()
