"""Shapes and a scalar-count model shared by MLX and the CPU decoder."""
from dataclasses import dataclass,asdict
import numpy as np
@dataclass(frozen=True)
class Design:
    d:int=192
    f:int=576
    n:int=5
    pre:int=2
    stride:int=3
    g:int=256
    gf:int=768
    gn:int=8
    local:int=192
    distant:tuple=(3,)
    global_window:int=192
    far:tuple=(1,4,7)
    orders:tuple=(2,3,4,5,6,8)
    rows:int=32768
    sub:int=96
    rotary:int=32
    theta:float=10000.
    init_q:float=1.5
    cap:float=24.
    def __post_init__(self):
        assert self.d%64==self.g%64==0 and self.n>self.pre
        assert (self.g==0)==(self.gn==0)==(self.stride==1)
        assert self.local%2==self.global_window%2==0
        assert not self.orders or (self.rows&(self.rows-1)==0 and self.rows>=256)
        assert max(self.orders,default=1)<=8
    @classmethod
    def load(cls,p):
        return cls(**{k:tuple(v) if isinstance(v,list) else v for k,v in p.items()})
    def count(self):
        def stack(d,f,n):
            return (4*d*d+2*d*f+2+d//64)*n
        total=self.d*257*2+stack(self.d,self.f,self.n)
        if self.g:
            total+=stack(self.g,self.gf,self.gn)+2*self.d*self.stride*self.g
        if self.orders:
            total+=len(self.orders)*self.rows*self.sub + len(self.orders)*self.sub*self.d
        return total
    def sizes(self,kind):
        if kind=='m':return self.d,self.f,self.n,self.local,self.distant
        return self.g,self.gf,self.gn,self.global_window,self.far
    def layout(self,kind,j):
        d,f,n,cap,far=self.sizes(kind)
        # A long layer is global. Others work on staggered non-overlapping causal blocks.
        if j in far:return 0,0
        return cap,(cap//2 if j%2 else 0)
def design(key):
    return {
        'three':Design(),
        'four':Design(stride=4,n=4,pre=1,f=512,g=320,gf=960,distant=(2,)),
        'flat':Design(n=9,pre=0,stride=1,g=0,gf=0,gn=0,distant=(3,7),far=()),
        'small':Design(n=4,pre=1,d=128,f=384,g=192,gf=576,gn=4,distant=(2,),far=(1,),orders=(2,4),rows=8192,sub=64),
    }[key]
def features(raw,c):
    """At prediction t, only raw[:t] contributes, including all causal n-grams."""
    t=raw.shape[1]
    assert raw.dtype==np.uint8
    x=np.empty(raw.shape,dtype=np.int32)
    x[:,0]=256
    x[:,1:]=raw[:,:-1]
    if not c.orders:return x,np.zeros((*raw.shape,0),np.int32)
    # Compute integer suffixes little-endian (most recent byte least significant).
    prev=np.pad(raw.astype(np.uint64),((0,0),(8,0)))
    bits=np.zeros(raw.shape,dtype=np.uint64)
    ix=[]
    for j in range(max(c.orders)):
        bits |= prev[:,7-j:t+7-j]<<(8*j)
        if j+1 in c.orders:
            v=bits*np.uint64(0x9E3779B97F4A7C15)
            v ^= v>>29
            v*=np.uint64(0xD6E8FEB86659FD93)
            v ^= v>>32
            ix.append(((v & (c.rows-1))+c.rows*len(ix)).astype(np.int32))
    return x,np.stack(ix,axis=2)
if __name__=='__main__':
    for k in ('three','four','flat','small'):print(k,design(k).count())
