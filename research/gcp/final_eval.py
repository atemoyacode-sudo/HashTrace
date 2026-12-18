"""Final BPB of one GCP-trained pair (GCP_PLAN.md): flat4x and Byte1-30M of the same seed, scored at every byte with
the code of independent_eval.py (fresh 18 docs, or the official 13 with --official), paired difference and 95% interval
by evaluate.resample. Differs from independent_eval.py only in where the weights come from: both from the GCP run.
usage: python3 gcp/final_eval.py SEED FLAT_WEIGHTS BYTE1_PT DEST.json [--official]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import *  # noqa: F401,F403  (reference, corpus, paired)
from extra_data import load
from local import SPEED
from safetensors import safe_open
sys.path.insert(0, str(SPEED))
import decoder as db  # noqa: E402

SHAPE = json.loads((HERE / 'trials/cu_flat4x/run.json').read_text())['shape']


@torch.inference_mode()
def main(a):
    for s in (17, 27):
        assert json.loads((HERE / f'trials/cu_flat4x{s}/run.json').read_text())['shape'] == SHAPE
    c = Design.load(SHAPE)
    with safe_open(str(a.flat), framework='pt', device='cpu') as f:
        assert f.metadata()['id'] == f'flat4x_eff_s{a.seed}', f.metadata()
        w = {k: f.get_tensor(k) for k in f.keys() if not k.startswith('opt.')}
    assert c.count() == sum(v.numel() for v in w.values()) == 22318509
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in w.values())
    ref = db.byte1_30m()
    ck = torch.load(a.byte1, weights_only=True, map_location='cpu')
    assert ck['args']['seed'] == a.seed and ck['args']['train_bytes'] == 300000000, ck['args']
    ref.load_state_dict(ck['state_dict'], strict=True)
    ref.eval()
    assert sum(p.numel() for p in ref.parameters()) == 30295568
    if a.official:
        docs = data_splits()[2]
        seq = [read(d) for d in docs]
        m = dict(np.load(MASK))
    else:
        docs, seq, m = load()
    assert not a.dest.exists() and not a.dest.with_suffix('.npz').exists()
    base = m['base']
    groups = np.array([x['category'] for x in docs])
    idx = ~m['seen']
    assert len(idx) == base[-1] and len(docs) == (13 if a.official else 18)
    assert np.array_equal(base, np.cumsum([0] + list(map(len, seq))))
    assert all(sha(x) == d['sha256'] for d, x in zip(docs, seq))
    if a.official:
        assert idx.sum() == 879699 and (idx & m['no17']).sum() == 616384
    masks = {'all': np.ones(len(idx), bool), 'unseen': idx, 'strict': idx & m['no17']}
    for k in CATS:
        masks[k] = idx & np.repeat(groups == k, np.diff(base))
    r = np.full(len(idx), np.nan)
    y = r.copy()
    counts = np.zeros(len(idx), np.uint8)
    torch.set_num_threads(a.threads)
    start = time.monotonic()
    nw = 0
    for j, x in enumerate(seq):
        for i, l, b in windows(len(x)):
            arr = np.frombuffer(x[i:b], np.uint8)[None, :].copy()
            n = torch.from_numpy(arr).long()
            block = slice(base[j] + l, base[j] + b)
            r[block] = bits(ref(n), n)[0, l - i:].numpy()
            y[block] = bits(forward(arr, c, w), n)[0, l - i:].numpy()
            counts[block] += 1
            nw += 1
        print(j + 1, len(x), 'seconds', round(time.monotonic() - start, 1), flush=True)
    assert np.isfinite(r).all() and np.isfinite(y).all() and (counts == 1).all()
    if a.official:
        assert nw == 358
    score = paired(y, r, base, groups, masks)
    result = dict(seed=a.seed, split='val' if a.official else 'fresh', n=len(y), windows=nw, results=score,
                  flat_weights=filehash(a.flat), byte1_weights=filehash(a.byte1), code=filehash(Path(__file__)),
                  seconds=time.monotonic() - start)
    a.dest.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(a.dest.with_suffix('.npz'), y=y.astype('f'), ref=r.astype('f'))
    print('finished', json.dumps(score['unseen'] | {'per_doc': None}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed', type=int)
    p.add_argument('flat', type=Path)
    p.add_argument('byte1', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--official', action='store_true')
    p.add_argument('--threads', type=int, default=6)
    main(p.parse_args())
