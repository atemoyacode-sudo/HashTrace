"""C++ weight packing and state management for single-stream decode."""
from reference import *
from local import HERE
import ctypes as C
lib=C.CDLL(str(HERE/'stream.dylib'))
I,P,B=C.c_int,C.c_void_p,C.c_char_p
for name,ret,args in [('live_new',P,[P,P,I]),('live_free',None,[P]),('live_clone',P,[P]),
                       ('live_run',I,[P,B,I,P]),('live_counts',I,[P,P])]:
    fn=getattr(lib,name);fn.restype=ret;fn.argtypes=args
class Machine:
    def __init__(self,c,w):
        self.c=c
        mask=lambda a:sum(1<<x for x in a)
        self.cfg=np.array([c.d,c.f,c.n,c.pre,c.stride,c.g,c.gf,c.gn,c.local,mask(c.distant),
                   c.global_window,mask(c.far),len(c.orders),c.rows,c.sub,c.rotary,mask([x-1 for x in c.orders]),round(c.cap*1000)],np.int32)
        keys=['emb','head']
        if c.orders:keys+=['grams','mapping']
        def stack(z,n):
            for j in range(n):
                keys.extend(z+str(j)+t for t in ('qkv','o','up','dn','mix','scale'))
        stack('m',c.n)
        if c.g:
            keys+=['compress','expand']
            stack('g',c.gn)
        assert set(keys)==set(w) and len(keys)==len(w)
        assert len(c.orders)==len(set(c.orders)) and tuple(sorted(c.orders))==c.orders
        self.arr=torch.cat([w[k].float().reshape(-1) for k in keys]+[phases(c,3457).reshape(-1)]).numpy()
        assert self.arr.size==c.count()+c.rotary*3457
    def start(self):
        return Context(self,lib.live_new(self.cfg.ctypes.data,self.arr.ctypes.data,self.arr.size))
class Context:
    def __init__(self,engine,p):
        self.p,self.engine=p,engine
        if not p:raise RuntimeError('live init')
    def __del__(self):
        if self.p:lib.live_free(self.p)
    def clone(self):return Context(self.engine,lib.live_clone(self.p))
    def run(self,raw,trace=False):
        assert isinstance(raw,bytes)
        y=np.empty((len(raw),257),np.float32) if trace else None
        val=lib.live_run(self.p,raw,len(raw),y.ctypes.data if trace else None)
        assert val>=0
        return val,y
    def count(self):
        v=np.zeros(2,np.int32)
        assert lib.live_counts(self.p,v.ctypes.data)==0
        return tuple(map(int,v))
def check(c,w,seq,m=None):
    if m is None:m=Machine(c,w)
    x=np.frombuffer(seq,np.uint8)[None,:]
    y=forward(x,c,w)[0]
    ctx=m.start()
    cs,q=ctx.run(seq,True)
    assert cs==int(q.argmax(1).sum())
    assert ctx.count()==(len(seq),len(seq)//c.stride+1 if c.g else 0)
    d=(torch.from_numpy(q).log_softmax(-1)-y.log_softmax(-1)).abs()
    return dict(n=len(seq),max_error=float(d.max()),mean_error=float(d.mean()),diff=int((q.argmax(1)!=y.argmax(-1).numpy()).sum()))
if __name__=='__main__':
    import sys
    from corpus import data_splits,read
    c,w,cfg=load_run(sys.argv[1],partial='partial' in sys.argv)
    m=Machine(c,w);doc=read(data_splits()[1][1])
    for l in [2,95,96,99,191,192,193,387,1536,2862,3456]:
        result=check(c,w,doc[:l],m)
        print(result)
        assert result['max_error']<.002 and result['diff']==0
    for t in [1,3,95,192,451,770]:
        a=np.frombuffer(doc[:950],np.uint8)[None].copy()
        b=a.copy();b[:,t:]^=128
        p,q=forward(a,c,w),forward(b,c,w)
        torch.testing.assert_close(p[:,:t+1],q[:,:t+1],rtol=1e-6,atol=1e-6)
        assert not torch.equal(p[:,t+1:],q[:,t+1:])
    print('prefix invariant')
