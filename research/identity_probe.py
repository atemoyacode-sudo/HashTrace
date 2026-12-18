"""Test two roles for a suffix embedding: cross-document statistics and a repeat key.
A constant XOR per sequence is a bijection within an order's table. A fresh XOR per position
destroys repeat identities. Both give individual positions the same marginal random index.
This is a diagnostic intervention, not an estimator of causal bits available to a retrained model.
"""
from pathlib import Path
import argparse,time
from unittest.mock import patch
import numpy as np
import torch
import json
import reference as ref
from corpus import CATS,data_splits,get_numpy,filehash
from config import features

def transform(x,c,orders,kind,rng):
    prev,h=features(x,c)
    b,t,l=h.shape
    for q in orders:
        j=c.orders.index(q)
        mask=rng.integers(0,c.rows,(b,t),dtype=np.int32)
        if kind=='tied':mask=mask[:,:1]
        old=h[:,:,j].copy()
        h[:,:,j]^=mask
        assert np.all(h[:,:,j]//c.rows==j)
        if kind=='tied':
            for m in range(b):
                a=old[m]
                z=h[m,:,j]
                assert np.array_equal(np.sort(np.unique(a,return_counts=True)[1]),np.sort(np.unique(z,return_counts=True)[1]))
                assert np.all((a^z)==mask[m,0])
    return prev,h

@torch.inference_mode()
def main(a):
    c,w,conf=ref.load_run(a.run,a.partial)
    assert not a.out.exists()
    torch.set_num_threads(a.threads)
    _,dev,_=data_splits()
    data=[]
    for k in CATS:
        docs=[get_numpy(d) for d in dev if d['category']==k]
        for j in range(a.windows):
            data.append(np.stack([d[j*1536:(j+1)*1536] for d in docs]))
    base=[];start=time.monotonic()
    for x in data:
        base.append(ref.bits(ref.forward(x,c,w),torch.from_numpy(x)).numpy())
    base=np.stack(base)
    _,n,l=base.shape
    groups=[(x,) for x in c.orders]+[tuple(x for x in c.orders if x>=5),tuple(c.orders)]
    result={}
    for ids in groups:
        if not ids:continue
        samples={}
        for mode in ['tied','new']:
            rows=[]
            for r in range(a.repeats):
                rs=np.random.default_rng(171211+r)
                with patch.object(ref,'features',lambda x,c:transform(x,c,ids,mode,rs)):
                    values=[]
                    for x in data:values.append(ref.bits(ref.forward(x,c,w),torch.from_numpy(x)).numpy())
                assert ref.features is features
                d=np.stack(values)-base
                rows.append(d.reshape(len(CATS),a.windows,n,l).mean((1,3),dtype=float))
            samples[mode]=np.stack(rows)
        q=samples['new']-samples['tied']
        name=','.join(map(str,ids))
        result[name]=dict(tied=float(samples['tied'].mean()),fresh=float(samples['new'].mean()),
                          extra=float(q.mean()),extra_by_cat=q.mean((0,2)).tolist(),extra_trials=q.mean((1,2)).tolist(),
                          extra_by_doc=q.mean(0).flatten().tolist())
        print(name,*(round(result[name][i],5) for i in ['tied','fresh','extra']),
              round(time.monotonic()-start,1),flush=True)
    report=dict(id=conf['id'],partial=a.partial,repeats=a.repeats,bytes=int(base.size),split='train/dev',
                code=filehash(__file__),mean=float(base.mean()),category=CATS,result=result)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--windows',type=int,default=2)
    main(p.parse_args())
