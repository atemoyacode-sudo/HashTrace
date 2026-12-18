"""Extra, retrospective strata within 64+17 novel. Never imported for prediction."""
import argparse, subprocess, tempfile, sys
from corpus import HERE, DATA, MASK, CATS, filehash, data_splits, read, np, json, Path
from extra_data import load
from combine import paired_seeds

def keys(queries, sources):
    with tempfile.TemporaryDirectory() as tmp:
        spec=[]
        for i,buf in enumerate(queries):
            path=Path(tmp)/f'query_{i}'
            path.write_bytes(buf)
            spec.append('Q'+str(path))
        spec += ['T'+str(p) for p in sources]
        y=subprocess.run([str(HERE/'match'),'--short'],input=('\n'.join(spec)+'\n').encode(),
                         stdout=subprocess.PIPE,check=True).stdout
    assert len(y)==2*sum(map(len,queries))
    end8,answer=np.frombuffer(y,dtype=np.uint8).astype(bool).reshape((2,-1))
    past=np.roll(end8,1)
    b=np.cumsum([0]+list(map(len,queries)))
    past[b[:-1]]=False
    assert not (answer&~past).any()
    return past,answer

def test():
    rng=np.random.default_rng(30068)
    e=[b'abcd',b'efghijklmn',b'12345678',b'123456789',b'AAA\0BBBB\0',b'ABCDEFGH']
    for _ in range(50):
        e.append(rng.integers(0,3,rng.integers(2,400),np.uint8).tobytes())
    d=[b'abcdefghijklm',b'12345678',b'AAA\0BBBB\0',b'1234',b'56789']
    for _ in range(20):d.append(rng.integers(0,3,700,np.uint8).tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        paths=[]
        for i,buf in enumerate(d):
            p=Path(tmp)/str(i)
            p.write_bytes(buf);paths.append(p)
        a,b=keys(e,paths)
    for k,result in enumerate((a,b)):
        values={x[i:i+8+k] for x in d for i in range(len(x)-7-k)}
        brute=np.array([i>=8 and x[i-8:i+k] in values for x in e for i in range(len(x))])
        np.testing.assert_array_equal(result,brute)
    print('exact match, boundary, zero and final training-suffix cases passed',int(a.sum()),int(b.sum()))

def prepare(label):
    tr,dev,val=data_splits()
    dest=HERE/f'{label}_prefix.npz'
    assert not dest.exists()
    if label=='val':
        docs=val;seq=[read(d) for d in docs];m=dict(np.load(MASK))
    else:
        assert label=='fresh'
        docs,seq,m=load()
    assert np.array_equal(m['base'],np.cumsum([0]+[len(q) for q in seq]))
    past,answer=keys(seq,[DATA/d['file'] for d in tr+dev])
    u=(~m['seen'])&m['no17']
    for j in m['base'][:-1]:assert not u[j:j+16].any()
    assert not (answer&~past).any() and len(u)==len(answer)
    src=DATA/'manifest.json' if label=='val' else HERE/'independent/sources.json'
    np.savez_compressed(dest,past=past,answer=answer,strict=u,base=m['base'],
                         cat=[d['category'] for d in docs],code=filehash(__file__),
                         matcher=filehash(HERE/'match.cpp'),manifest=filehash(DATA/'manifest.json'),docs=filehash(src))
    print(label,'total',u.sum(),'prefix8 unseen',(u&~past).sum(),
          'known prefix, new answer',(u&past&~answer).sum(),'9 known',(u&answer).sum())

def summarize(label,paths):
    p=HERE/f'{label}_prefix.npz'
    m=dict(np.load(p))
    assert m['manifest']==filehash(DATA/'manifest.json') and m['matcher']==filehash(HERE/'match.cpp')
    fresh=label=='fresh'
    assert m['docs']==filehash(HERE/'independent/sources.json' if fresh else DATA/'manifest.json')
    orig=np.load(HERE/'independent/masks.npz' if fresh else MASK)
    u=m['strict'];a=m['past'];b=m['answer'];bounds=m['base'];cat=m['cat']
    assert np.array_equal(u,~orig['seen']&orig['no17']) and np.array_equal(bounds,orig['base'])
    parts=dict(prefix8_novel=u&~a,answer9_novel_only=u&a&~b,answer9_present=u&b)
    assert np.array_equal(sum(parts.values()),u.astype(int))
    pairs=[];weights=[]
    for run in paths:
        source=HERE/'independent'/(run.name+'.json') if fresh else run/'paired.json'
        t=json.loads(source.read_text())
        assert t['split']==label and t['source_split']==m['docs']
        assert t['weights']==filehash(run/'weights.safetensors')
        z=np.load(source.with_suffix('.npz'))
        weights.append(t['weights'])
        pairs.append([z[k].astype(float) for k in ('y','ref','post','ref_post','adapt','ref_adapt')])
    assert len(set(weights))==len(weights)
    out=dict(masks=filehash(p),weights=weights,code=filehash(__file__),results={})
    for key,losses in zip(('raw','both','both_adapt'),np.stack(pairs).reshape(len(paths),3,2,-1).transpose(1,2,0,3)):
        q,r=losses
        out['results'][key]={}
        for name,v in parts.items():
            row=paired_seeds(q,r,v,bounds,cat)
            out['results'][key][name]=row
            print(label,key,name,row['n'],round(row['trial'],6),round(row['reference'],6),
                  round(row['delta'],6),np.round(row['ci_docs'],6))
        assert abs(sum(float(z['delta'])*z['n'] for z in out['results'][key].values())/u.sum()
                   -float((q[:,u]-r[:,u]).mean()))<1e-8
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['test','prepare','report'])
    ap.add_argument('runs',type=Path,nargs='*')
    ap.add_argument('--split',choices=['val','fresh','all'],default='all')
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    if a.action=='test':test()
    else:
        labels=('val','fresh') if a.split=='all' else (a.split,)
        if a.action=='prepare':
            for label in labels:prepare(label)
        else:
            assert a.out and not a.out.exists() and a.runs
            result={k:summarize(k,a.runs) for k in labels}
            a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
