"""Keep the data in RAM, no auxiliary training corpus or persistent retrieval index."""
import hashlib, json
from pathlib import Path
import numpy as np
from local import ROOT, HERE, DATA, MASK
CATS=('code','ja','en')
def sha(x):return hashlib.sha256(x).hexdigest()
def filehash(file):
    with Path(file).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def overlap(a,b):
    assert a and b, 'empty split'
    for k in ('doc_id','sha256'):
        inter={x[k] for x in a}&{x[k] for x in b}
        assert not inter, (k,inter)
    def ids(rows):
        return {s['sha256'] for d in rows for s in d['sources']}
    common=ids(a)&ids(b)
    assert not common,[(d['doc_id'],s) for d in a+b for s in d['sources'] if s['sha256'] in common]
def data_splits():
    raw=(DATA/'manifest.json').read_bytes()
    assert sha(raw)==json.loads((MASK.parent/'data.json').read_text())['manifest_sha']
    m=json.loads(raw)
    assert m['manifest_sha256']=='404836f5f3cc021f2d47dae5ecc84161e8bd062d609bbd36bc4dac2333a0b29f'
    rows=m['docs']
    v=[x for x in rows if x['split']=='val']
    t=[x for x in rows if x['split']=='train']
    assert (len(t),len(v),len(rows))==(2673,13,2686)
    overlap(t,v)
    # Split solely by document and hash, before inspecting content.
    dev=[]
    for c in CATS:
        candidates=sorted((d for d in t if d['category']==c),key=lambda d:sha(('r1'+d['doc_id']).encode()))
        dev.extend(candidates[:5])
    ids={s['sha256'] for d in dev for s in d['sources']}
    train=[d for d in t if not any(s['sha256'] in ids for s in d['sources'])]
    overlap(train,dev)
    return train,dev,v
def read(d):
    x=(DATA/d['file']).read_bytes()
    assert len(x)==d['bytes'] and sha(x)==d['sha256']
    return x
def get_numpy(d):
    return np.frombuffer(read(d),np.uint8)
def windows(n,L=3456,C=864):
    t=0
    while t<n:
        stop=min(t+L,n)
        yield t,(t+C if t else 0),stop
        if stop==n:break
        t+=L-C
def sample_stream(docs,L,batch,seed=1234):
    # New offset each pass, no cross-document targets, no partials.
    rng=np.random.default_rng(seed)
    rows=[get_numpy(d) for d in docs]
    buf=[]
    while True:
        picks=[]
        for j,x in enumerate(rows):
            offset=int(rng.integers(0,L))
            picks.extend((j,t) for t in range(offset,len(x)-L+1,L))
        rng.shuffle(picks)
        assert len(picks)>=batch
        for j,t in picks:
            buf.append(rows[j][t:t+L])
            if len(buf)==batch:
                yield np.stack(buf)
                buf.clear()
def small_dev(dev,length,n):
    catpos={c:0 for c in CATS}
    arrays=[]
    for d in dev:
        c=d['category']
        x=get_numpy(d)
        for t in range(0,len(x)-length+1,length):
            if catpos[c]>=n:break
            catpos[c]+=1;arrays.append(x[t:t+length])
    assert len(arrays)==len(CATS)*n,catpos
    return np.stack(arrays)
def byte1(seed=7):
    s=ROOT/'gpu_30m/full'/f'Byte1_w512x10_s{seed}_lr1e-3.json'
    ref=json.loads(s.read_text())
    assert ref['env']['manifest_sha256']==json.loads((DATA/'manifest.json').read_text())['manifest_sha256']
    data=np.load(ROOT/f'byte_memory/gap_30m/Byte1_s{seed}_ctx0.npz')
    masks=np.load(MASK)
    assert np.array_equal(data['doc_base'],masks['base'])
    y=data['loss'].astype(float)
    assert abs(y.mean()-ref['evals'][-1]['bpb'])<1e-6
    assert abs(y[~masks['seen']].mean()-ref['evals'][-1]['bpb_unseen'])<1e-6
    return y,data['winpos']
if __name__=='__main__':
    t,d,v=data_splits()
    for bad in [[],d+[t[0]],[dict(d[0],sha256=t[0]['sha256'])],[dict(d[0],sources=t[0]['sources'])]]:
        try:overlap(t,bad)
        except AssertionError:pass
        else:raise ValueError('overlap fixture')
    for tag,xs in [('train',t),('dev',d),('val',v)]:
        print(tag,len(xs),sum(row['bytes'] for row in xs),[sum(row['bytes'] for row in xs if row['category']==c) for c in CATS])
    print('dev ids',[x['doc_id'] for x in d])
    print('full coverage and mask checks')
    bits,pos=byte1()
    mask=np.load(MASK)
    assert np.array_equal(mask['base'],np.cumsum([0]+[r['bytes'] for r in v]))
    assert np.array_equal(mask['seen'],np.concatenate([np.load(DATA/'val_seen.npz')[r['doc_id']] for r in v]))
    for i,r in enumerate(v):
        q=read(r);n=0
        for a,b,c in windows(len(q)):
            assert n==b
            assert np.array_equal(pos[mask['base'][i]+b:mask['base'][i]+c],np.arange(b-a,c-a))
            n=c
        assert n==len(q)
    print('ok',bits.mean(),bits[~mask['seen']].mean(),bits[~mask['seen']&mask['no17']].mean())
    print('dev',small_dev(d,1536,32).shape)
