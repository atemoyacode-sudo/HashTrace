"""Trial of online kernel adaptation on development data only."""
from history import correct
import ctypes as ct
from reference import load_run,np,torch,bits,forward
from dev_compare import masks
from corpus import data_splits,read,windows,HERE,Path,filehash,json
from evaluate import resample
import time,argparse
lib=ct.CDLL(str(HERE/'adaptive.dylib'))
P=ct.c_void_p
lib.adapt_predict.argtypes=[ct.c_int,ct.c_char_p,P,P,P]
lib.adapt_predict.restype=ct.c_int
lib.adapt_bytes.restype=ct.c_long

def process(raw,pred,trace=False):
    n=len(raw)
    assert isinstance(raw,bytes) and pred.shape==(n,257)
    p=np.ascontiguousarray(pred,dtype='f')
    out=np.zeros((n,7),np.float64)
    q=np.zeros((n,257),np.float32) if trace else None
    rc=lib.adapt_predict(n,raw,p.ctypes.data,out.ctypes.data,q.ctypes.data if trace else None)
    assert rc==0 and np.isfinite(out).all()
    # The posterior assigns 0.52 prior to unaltered B for each of 10 contexts.
    assert (out[:,-1]-out[:,0]).sum()<10*np.log2(1/.52)+.1
    if trace:return out,q
    return out
def check():
    rng=np.random.default_rng(1241)
    z=rng.normal(0,2,(3456,257)).astype('f')
    h=rng.integers(0,256,3456,dtype=np.uint8)
    raw=h.tobytes()
    out,q=process(raw,z,True)
    np.testing.assert_allclose(q.sum(1),1,atol=2e-6)
    np.testing.assert_allclose(-np.log2(q[np.arange(len(h)),h].astype(float)),out[:,-1],atol=1.e-7)
    np.testing.assert_allclose(out[:,0],correct(raw,z),atol=1.e-7)
    for i in [0,7,128,1536,3000,3455]:
        v=z.copy();v[i+1:]*=-1
        b=h.copy();b[i:]^=129
        _,p=process(b.tobytes(),v,True)
        np.testing.assert_array_equal(q[:i+1],p[:i+1])
    print('normalized, unaltered B, loss bound and prefix checks passed',flush=True)
@torch.inference_mode()
def run(a):
    assert not a.dest.exists()
    torch.set_num_threads(3)
    c,w,cfg=load_run(a.run,a.partial)
    m=masks()
    docs=data_splits()[1]
    losses=np.full((len(m['seen']),7),np.nan)
    start=time.monotonic();timed=0;total=0
    for i,d in enumerate(docs):
        data=read(d)
        if not a.full:data=data[:3456]
        for s,l,r in windows(len(data)):
            raw=data[s:r]
            x=np.frombuffer(raw,np.uint8)[None,:].copy()
            scores=forward(x,c,w)[0].numpy()
            t0=time.monotonic()
            v=process(raw,scores)
            timed+=time.monotonic()-t0
            total+=len(raw)
            dest=slice(m['base'][i]+l,m['base'][i]+r)
            losses[dest]=v[l-s:]
    valid=np.isfinite(losses[:,0])
    if a.full:assert valid.all()
    report=dict(id=cfg['id'],full=a.full,partial=a.partial,extra_state_bytes=lib.adapt_bytes(),
                cpu_us=1e6*timed/total,seconds=time.monotonic()-start,
                files={k:filehash(HERE/k) for k in ('adaptive.cpp','adaptive.hpp','adapt_test.py','history.hpp')})
    for key,idx in {'all':valid,'unseen':valid&~m['seen'],'strict':valid&~m['seen']&m['no17']}.items():
        s=resample(losses[:,-1]-losses[:,0],idx,m['base'],m['category'])
        s.update(n=int(idx.sum()),bpb=losses[idx].mean(0).tolist())
        report[key]=s
        print(key,s['n'],round(s['delta'],6),np.round(s['ci'],6),np.round(s['bpb'],6),flush=True)
    print('MB',lib.adapt_bytes()/1e6,'us/B',report['cpu_us'])
    a.dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--partial',action='store_true');p.add_argument('--full',action='store_true')
    a=p.parse_args()
    check()
    run(a)
