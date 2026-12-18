"""Causal byte stream plus a slower trunk that can only read completed groups."""
import math
import mlx.core as mx
import mlx.nn as nn
from config import Design

def init(c:Design,seed=7):
    mx.random.seed(seed)
    w={}
    def mat(k,r,col,scale=1.,std=None):
        p=mx.random.normal((r,col))*((scale/math.sqrt(col)) if std is None else std)
        w[k]=p
    def stack(z):
        d,f,n,_,_=c.sizes(z)
        for j in range(n):
            key=z+str(j)
            mat(key+'qkv',3*d,d)
            mat(key+'o',d,d,.10)
            mat(key+'up',f,d,.78)
            mat(key+'dn',d,f,.10)
            w[key+'mix']=mx.array([1.,0.])
            w[key+'scale']=mx.full((d//64,),float(c.init_q))
    mat('emb',257,c.d,std=.25)
    mat('head',257,c.d,std=.01)
    if c.orders:
        mat('grams',len(c.orders)*c.rows,c.sub,std=.055)
        mat('mapping',c.d,len(c.orders)*c.sub)
    stack('m')
    if c.g:
        mat('compress',c.g,c.d*c.stride)
        mat('expand',c.d*c.stride,c.g,.35)
        stack('g')
    assert sum(a.size for a in w.values())==c.count()<=30_000_000
    return w
def norm(x):
    return mx.fast.rms_norm(x,None,1e-6)
def forward(w,prev,idx,c,typ=mx.bfloat16):
    b,t=prev.shape
    assert t%c.stride==0
    def linear(x,k):
        return x@w[k].astype(typ).T
    def layer(x,x0,z,j):
        key=z+str(j)
        b,l,d=x.shape
        nh=d//64
        gain=w[key+'mix'].astype(typ)
        x=gain[0]*x+gain[1]*x0
        xq=linear(norm(x),key+'qkv')
        q,k,v=[u.reshape(b,l,nh,64).transpose(0,2,1,3) for u in mx.split(xq,3,-1)]
        def prep(r):
            return mx.fast.rope(norm(r),c.rotary,traditional=True,base=c.theta,scale=1.,offset=0)
        q=prep(q)*w[key+'scale'].astype(typ)[None,:,None,None]
        k=prep(k)
        cap,off=c.layout(z,j)
        def attention(q,k,v):
            return mx.fast.scaled_dot_product_attention(q,k,v,scale=.125,mask='causal').transpose(0,2,1,3)
        if cap==0 or l<=cap-off:
            y=attention(q,k,v).reshape(b,l,d)
        else:
            parts=[]
            if off:
                parts.append(attention(*(u[:,:,:off] for u in (q,k,v))).reshape(b,off,d))
            n=(l-off)//cap
            r=off+n*cap
            if n:
                def group(u):
                    return u[:,:,off:r].reshape(b,nh,n,cap,64).transpose(0,2,1,3,4).reshape(b*n,nh,cap,64)
                parts.append(attention(*(group(u) for u in (q,k,v))).reshape(b,n*cap,d))
            if r<l:parts.append(attention(*(u[:,:,r:] for u in (q,k,v))).reshape(b,l-r,d))
            y=mx.concatenate(parts,axis=1)
        x=x+linear(y,key+'o')
        h=mx.square(mx.maximum(linear(norm(x),key+'up'),0))
        return x+linear(h,key+'dn')
    x=w['emb'][prev].astype(typ)
    if c.orders:
        u=w['grams'][idx].astype(typ).reshape(b,t,-1)
        x=x+linear(u,'mapping')
    x0=x=norm(x)
    for j in range(c.pre):x=layer(x,x0,'m',j)
    if c.g:
        # The j-th block reads states j*s-s+1..j*s. State i has seen bytes [:i].
        s=c.stride
        block=mx.pad(norm(x[:,:t-s+1]),((0,0),(s-1,0),(0,0))).reshape(b,t//s,s*c.d)
        h0=h=linear(block,'compress')
        for j in range(c.gn):h=layer(h,h0,'g',j)
        x=x+linear(norm(h),'expand').reshape(b,t,c.d)
    for j in range(c.pre,c.n):x=layer(x,x0,'m',j)
    logit=linear(norm(x),'head').astype(mx.float32)
    return c.cap*mx.tanh(logit/c.cap)
def loss(w,prev,idx,truth,c,typ=mx.bfloat16):
    return nn.losses.cross_entropy(forward(w,prev,idx,c,typ),truth,reduction="mean")
