"""The five measures of GCP_PLAN.md from the GCP runs.
usage: python3 gcp/summarize.py OUT_DIR [FINAL_EVAL_DIR] > summary.json
OUT_DIR holds flat4x_s{seed}/result.json and byte1/Byte1_w512x10_s{seed}_eff.json (the bucket's out/);
FINAL_EVAL_DIR holds final_eval.py results named official_s{seed}.json and fresh_s{seed}.json."""
import json
import sys
from pathlib import Path

SEEDS = (7, 17, 27)
GIB = 2 ** 30


def load(out, model, seed):
    p = out / (f"flat4x_s{seed}/result.json" if model == "flat4x" else f"byte1/Byte1_w512x10_s{seed}_eff.json")
    d = json.loads(p.read_text())
    if model == "flat4x":
        end = [d["final"], d["train_bytes"], d["train_time_s"]]
        skip = 200  # trace step t = updates done
    else:
        end = [d["total_steps"], d["train_scored_bytes"], d["train_time_s"]]
        skip = 201  # trace step = updates done; the first point after 200 updates is logged at 201
    assert end[1] >= 299_000_000, (p, end)
    t = [x for x in d["trace"] if x[0] >= skip][0]
    curve = [dict(bytes=e["train_bytes"], time_s=e["train_time_s"], bpb_unseen=e["bpb_unseen"], bpb=e["bpb"]) for e in d["evals"]]
    assert len(curve) == 12, (p, len(curve))
    return dict(
        throughput_all=end[1] / end[2], throughput_steady=(end[1] - t[1]) / (end[2] - t[2]), steady_from_update=t[0],
        train_time_s=end[2], train_bytes=end[1],
        peak_train_gib=[x / GIB for x in d["peak_train"]], peak_eval_gib=[x / GIB for x in d["peak_eval"]],
        eval_s=sum(e["eval_s"] for e in d["evals"]), first_loss_bits=d["trace"][0][3],
        curve=curve, final_unseen=curve[-1]["bpb_unseen"])


def reach(curve, target):
    """Training time at which the unseen BPB first falls to the target, linear between evaluation points."""
    prev = None
    for p in curve:
        if p["bpb_unseen"] <= target:
            if prev is None:
                return dict(time_s=p["time_s"], note="already at the first point")
            f = (prev["bpb_unseen"] - target) / (prev["bpb_unseen"] - p["bpb_unseen"])
            return dict(time_s=prev["time_s"] + f * (p["time_s"] - prev["time_s"]),
                        bytes=prev["bytes"] + f * (p["bytes"] - prev["bytes"]))
        prev = p
    return None


def mean(xs):
    return sum(xs) / len(xs)


def main(out, final=None):
    runs = {m: {s: load(out, m, s) for s in SEEDS} for m in ("flat4x", "byte1")}
    per_seed = []
    for s in SEEDS:
        f, b = runs["flat4x"][s], runs["byte1"][s]
        row = dict(seed=s, target=b["final_unseen"])
        for name, r in (("flat4x", f), ("byte1", b)):
            row[name] = dict(reach_same_seed_byte1_final=reach(r["curve"], b["final_unseen"]),
                             **{f"reach_{t}": reach(r["curve"], t) for t in (1.30, 1.25, 1.22)})
        rf, rb = row["flat4x"]["reach_same_seed_byte1_final"], row["byte1"]["reach_same_seed_byte1_final"]
        row["time_ratio_to_target"] = rb["time_s"] / rf["time_s"] if rf and rb else None
        per_seed.append(row)
    summary = {}
    for m in ("flat4x", "byte1"):
        rs = [runs[m][s] for s in SEEDS]
        summary[m] = {k: mean([r[k] for r in rs]) for k in ("throughput_all", "throughput_steady", "train_time_s", "final_unseen", "eval_s")}
        summary[m]["peak_train_gib_max"] = [max(r["peak_train_gib"][i] for r in rs) for i in (0, 1)]
        summary[m]["peak_eval_gib_max"] = [max(r["peak_eval_gib"][i] for r in rs) for i in (0, 1)]
        summary[m]["first_loss_bits"] = [r["first_loss_bits"] for r in rs]
    summary["throughput_ratio_steady"] = summary["flat4x"]["throughput_steady"] / summary["byte1"]["throughput_steady"]
    summary["throughput_ratio_all"] = summary["flat4x"]["throughput_all"] / summary["byte1"]["throughput_all"]
    ratios = [r["time_ratio_to_target"] for r in per_seed]
    summary["time_ratio_to_target"] = dict(per_seed=ratios, mean=mean(ratios) if None not in ratios else None)
    ans = dict(runs=runs, per_seed=per_seed, summary=summary)
    if final:
        fin = {}
        for split in ("official", "fresh"):
            rows = {s: json.loads((final / f"{split}_s{s}.json").read_text())["results"] for s in SEEDS}
            fin[split] = {s: {k: {x: r[k][x] for x in ("n", "bpb", "reference", "delta", "ci", "wins")}
                              for k in ("unseen", "strict")} | {"docs": len(r["unseen"]["per_doc"])} for s, r in rows.items()}
            fin[split]["mean_delta_unseen"] = mean([rows[s]["unseen"]["delta"] for s in SEEDS])
        for s in SEEDS:  # the in-training evaluation and final_eval.py must agree on the official docs
            for m, key in (("flat4x", "bpb"), ("byte1", "reference")):
                assert abs(runs[m][s]["final_unseen"] - fin["official"][s]["unseen"][key]) < 1e-3, (m, s)
        ans["final"] = fin
    json.dump(ans, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
