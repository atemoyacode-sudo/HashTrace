"""flat4x training with the efficiency measurements of GCP_PLAN.md. learn.py is used unchanged.
- training time: GPU time of the optimizer steps only (batch preparation and evaluation excluded), as in train_byte.py
- peak VRAM: max_memory_allocated / max_memory_reserved, training and evaluation kept apart
- BPB over time: boxes' experiments/train.evaluate (the function that scores Byte1) at 12 evenly spaced points
usage: python3 learn_eff.py '{"shape": {...}, "seed": 7, "data": "code.bin", "boxes": "/path/boxes", "dest": "out/flat4x_s7"}'
       add "steps": N for a pilot, "check": "weights.safetensors" to only score saved weights"""
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import learn as L
from config import Design


class Flat:
    """Byte1-style call: logits for every position of sym, position i predicted from sym[:i] (BOS 256)."""

    def __init__(self, w, c, device):
        self.w, self.c = w, c
        self.ph = L.rotary(c, 3456, device, torch.float32)

    def __call__(self, sym):
        # PAD (257) only follows the real bytes and EOS; the model is causal, so scored positions never see it.
        return L.forward(self.w, sym.clamp(max=256), self.ph, self.c, torch.float32)

    def eval(self):
        pass

    def train(self):
        pass


def peaks(cuda):
    if not cuda:
        return [0, 0]
    torch.cuda.synchronize()
    return [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]


def reset(cuda):
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def main(a):
    boxes = Path(a["boxes"])
    sys.path[:0] = [str(boxes), str(boxes / "experiments")]
    from boxes.data import load_corpus
    from train import evaluate

    cuda = not a.get("cpu", False)
    device = "cuda" if cuda else "cpu"
    torch.set_num_threads(a.get("threads", 2))
    if cuda:
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    c = Design.load(a["shape"])
    dt = torch.bfloat16 if cuda else torch.float32
    docs = load_corpus(boxes / "data_v4")
    seen = dict(np.load(boxes / "data_v4" / "val_seen.npz"))

    def score(w):
        e0 = time.perf_counter()
        ev = evaluate(Flat(w, c, device), docs, 3456, 864, torch.device(device), batch=2, seen=seen)
        ev["eval_s"] = time.perf_counter() - e0
        return ev

    if a.get("check"):
        state, meta = L.read_state(Path(a["check"]), device)
        ev = score(state)
        print(json.dumps(dict(check=a["check"], bpb=ev["bpb"], bpb_unseen=ev["bpb_unseen"], eval_s=ev["eval_s"])), flush=True)
        return
    dest = Path(a["dest"])
    dest.mkdir(parents=True, exist_ok=False)
    data, dev, info = L.unpack(a["data"])
    b, T = 8, 1536
    steps = 300000000 // (T * b)
    final = a.get("steps", steps)
    evals = a.get("evals", 12)
    eval_at = {round(steps * (k + 1) / evals) for k in range(evals)}
    if final < steps:
        eval_at = {t for t in eval_at if t <= final} | {final}
    graph = cuda and a.get("graph", True)
    log = dict(model="flat4x", params=c.count(), seed=a["seed"], steps=steps, final=final, batch=b, length=T,
               device=torch.cuda.get_device_name(0) if cuda else "cpu", torch=torch.__version__, cuda=torch.version.cuda,
               precision=str(dt), graph=graph, code={**{k: L.filehash(Path(L.__file__).parent / k) for k in ("learn.py", "config.py")}, "learn_eff.py": L.filehash(Path(__file__))},
               evals=[], trace=[])
    w = L.init(c, a["seed"], device)
    o = L.new_opt(w)
    eng = L.Engine(w, o, c, b, dt, device, graph)
    L.verify(w, c, dt, device)
    inputs = L.stream(data, T, b, 1234)
    train_time, nbytes = 0.0, 0
    peak_train, peak_eval = [0, 0], [0, 0]
    reset(cuda)
    for t in range(1, final + 1):
        arr = next(inputs)
        t0 = time.perf_counter()
        v = eng.step(arr, t, steps)  # ends with loss.item(), which waits for the GPU
        train_time += time.perf_counter() - t0
        nbytes += b * T
        if t % 100 == 0 or t == 1:
            log["trace"].append([t, nbytes, train_time, v])
        if t % 1000 == 0:
            print(f"step {t} bpb {v:.4f} {nbytes / train_time:,.0f} B/s", flush=True)
        if t in eval_at:
            peak_train = [max(x, y) for x, y in zip(peak_train, peaks(cuda))]
            reset(cuda)
            ev = score(w)
            peak_eval = [max(x, y) for x, y in zip(peak_eval, peaks(cuda))]
            reset(cuda)
            ev.update(step=t, train_bytes=nbytes, train_time_s=train_time)
            log["evals"].append(ev)
            print(f"eval step {t}: bpb {ev['bpb']:.4f} unseen {ev['bpb_unseen']:.4f} train {train_time:.0f}s eval {ev['eval_s']:.0f}s", flush=True)
            L.atomic(dest / "result.json", log)
    peak_train = [max(x, y) for x, y in zip(peak_train, peaks(cuda))]
    log.update(train_time_s=train_time, train_bytes=nbytes, train_bytes_per_s=nbytes / train_time,
               peak_train=peak_train, peak_eval=peak_eval)
    L.store(dest / "weights.safetensors", w, dict(id=f"flat4x_eff_s{a['seed']}", step=final))
    L.atomic(dest / "result.json", log)
    print(f"done flat4x s{a['seed']}: unseen {log['evals'][-1]['bpb_unseen']:.4f} {log['train_bytes_per_s']:,.0f} B/s peak {peak_train}", flush=True)


if __name__ == "__main__":
    args = json.loads(sys.argv[1])
    ctx = contextlib.nullcontext() if args.get("cpu") else torch.cuda.stream(torch.cuda.Stream())
    with ctx:
        main(args)
