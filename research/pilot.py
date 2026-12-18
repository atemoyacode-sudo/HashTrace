"""End-to-end train step, memory, causality and weight persistence pilot."""
import json, time, sys, os, resource, math, tempfile, statistics
from pathlib import Path
from corpus import data_splits,sample_stream,small_dev
from config import design,features
import numpy as np
from net import mx,init,loss,forward
from optim import init_opt,step,schedule
from local import HERE
mx.set_cache_limit(384*1024**2)
mx.set_memory_limit(7*1024**3)
def build(c,compile=True):
    fn=mx.value_and_grad(lambda w,x,i,y:loss(w,x,i,y,c))
    def one(w,o,p,i,y,hyp):
        v,g=fn(w,p,i,y)
        W,O=step(w,g,o,hyp)
        return W,O,v/math.log(2.)
    return mx.compile(one) if compile else one
def pack(batch,c):
    p,i=features(batch,c)
    return mx.array(p),mx.array(i),mx.array(batch.astype(np.int32))
def verify(c,w):
    n=384
    rng=np.random.default_rng(123)
    a=rng.integers(0,256,(2,n),dtype=np.uint8)
    def pred(x):return np.array(forward(w,*pack(x,c)[:2],c,mx.float32))
    z=pred(a)
    for k in sorted({0,1,c.stride,95,191,192,263,331}):
        b=a.copy();b[:,k:]^=79
        v=pred(b)
        assert np.allclose(v[:,:k+1],z[:,:k+1],atol=1e-4),k
        assert not np.allclose(v[:,k+1:],z[:,k+1:]),k
    # With the same prefix and a different length, logits agree.
    cut=(195//c.stride)*c.stride
    assert np.allclose(pred(a[:,:cut]),z[:,:cut],atol=.001)
    scores=mx.zeros((1,5,257));targets=mx.array([[0,1,7,33,255]])
    from mlx.nn.losses import cross_entropy
    actual=lambda x:cross_entropy(x,targets,reduction='mean').item()
    assert abs(actual(scores)-math.log(257))<1e-5
    f=(mx.arange(257)==targets[:,:,None])*24.
    assert actual(f)<1e-5 and actual(-f)>23.
    with tempfile.TemporaryDirectory() as tmp:
        p=tmp+'/save.safetensors'
        mx.save_safetensors(p,w)
        saved=mx.load(p)
        assert sorted(w)==sorted(saved) and all(mx.array_equal(saved[k],a).item() for k,a in w.items())
    print('causal, loss signs, weights OK',flush=True)
def main():
    k=sys.argv[1]; length=int(sys.argv[2]); trials=int(sys.argv[3]); batches=list(map(int,sys.argv[4].split(',')))
    c=design(k)
    print('MLX',mx.__version__,mx.device_info()['device_name'],'numpy',np.__version__,k,c.count(),length,flush=True)
    train,dev,_=data_splits()
    q=small_dev(dev,length,1)
    w=init(c)
    verify(c,w)
    del w
    for batch in batches:
        stream=sample_stream(train,length,batch)
        f=build(c)
        w=init(c);o=init_opt(w)
        mx.eval(w,o)
        initial=loss(w,*pack(q,c),c).item()/math.log(2.)
        mx.reset_peak_memory()
        durations=[]
        vs=[]
        for t in range(1,trials+1):
            begin=time.monotonic()
            x,i,y=pack(next(stream),c)
            w,o,v=f(w,o,x,i,y,schedule(t,2000,warm=40))
            mx.eval(w,o,v)
            value=v.item()
            assert math.isfinite(value) and value<25
            dt=time.monotonic()-begin
            vs.append(value);durations.append(dt)
            if t in (1,2,trials):print('step',t,round(dt,4),round(value,4),'peak',mx.get_peak_memory()/1e9,flush=True)
        after=loss(w,*pack(q,c),c).item()/math.log(2.)
        speed=(batch*length)/statistics.mean(durations[2:])
        print(json.dumps(dict(batch=batch,length=length,steps=trials,bytes_s=speed,hours300=3e8/speed/3600,
              peak=mx.get_peak_memory(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,initial=initial,after=after)),flush=True)
        del w,o,f,stream
        mx.clear_cache()
if __name__=="__main__":main()
