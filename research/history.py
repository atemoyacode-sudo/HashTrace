from local import HERE
import ctypes as ct
import numpy as np
_lib=ct.CDLL(str(HERE/'history.dylib'))
P=ct.c_void_p
_lib.correct.argtypes=[ct.c_int,ct.c_char_p,P,P,P,P]
_lib.correct.restype=ct.c_int
def correct(raw,scores,trace=False):
    assert isinstance(raw,bytes)
    scores=np.ascontiguousarray(scores,dtype=np.float32)
    assert scores.shape==(len(raw),257)
    out=np.zeros(len(raw),np.float64)
    probs=np.empty_like(scores) if trace else None
    per=np.empty((len(raw),8),np.float32) if trace else None
    assert _lib.correct(len(raw),raw,scores.ctypes.data,out.ctypes.data,
                        probs.ctypes.data if trace else None,per.ctypes.data if trace else None)==0
    if trace:return out,probs,per
    return out
if __name__=='__main__':
    import time
    rng=np.random.default_rng(71)
    n=3456
    fake=rng.normal(0,2,(n,257)).astype('f').clip(-24,24)
    raw=rng.integers(0,16,n,dtype=np.uint8)
    raw[200:800]=np.tile(raw[120:140],30)
    b,p,e=correct(raw.tobytes(),fake,True)
    ref=fake-np.max(fake,axis=1,keepdims=True)
    ref=np.exp(ref);ref/=ref.sum(1,keepdims=True)
    np.testing.assert_allclose(e[:,0],ref[np.arange(n),raw],rtol=2e-5,atol=1.e-10)
    np.testing.assert_allclose(b,-np.log2(p[np.arange(n),raw]),atol=2.e-6)
    np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
    # Bayesian log loss of any full window against its unmodified baseline.
    assert b.sum()+np.log2(e[:,0].astype(float)).sum() < 10*np.log2(1/.45)+.1
    for k in [0,1,2,31,254,999,2423,3455]:
        a=raw.copy();a[k:]^=47
        c=fake.copy();c[k+1:]*=-1
        np.testing.assert_equal(correct(a.tobytes(),c,True)[1][:k+1],p[:k+1])
    t=time.monotonic()
    for _ in range(5):correct(raw.tobytes(),fake)
    print('prefix, loss and regret bound OK',round(1.e6*(time.monotonic()-t)/5/n,2),'us/B')
