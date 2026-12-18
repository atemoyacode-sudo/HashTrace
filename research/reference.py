"""Independent FP32 forward, run on Mac CPU. Uses the byte target only to define the next input."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import math,json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from pathlib import Path
from config import Design,features
from corpus import filehash
torch.set_num_threads(1)
def load_run(run,partial=False):
    run=Path(run)
    cfg=json.loads((run/'run.json').read_text())
    c=Design.load(cfg['shape'])
    p=run/('resume.safetensors' if partial else 'weights.safetensors')
    if not partial:assert filehash(p)==json.loads((run/'complete.json').read_text())['sha']
    with safe_open(str(p),framework='pt',device='cpu') as f:
        assert f.metadata()['id']==cfg['id']
        w={k:f.get_tensor(k) for k in f.keys() if not k.startswith('opt.')}
    assert c.count()==sum(v.numel() for v in w.values())==cfg['params']<=30000000
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in w.values())
    return c,w,cfg
def phases(c,l):
    f=torch.arange(0,c.rotary,2,dtype=torch.float32)
    t=torch.arange(l,dtype=torch.float32)[:,None]*torch.exp(-f*math.log(c.theta)/c.rotary)
    return torch.stack((t.cos(),t.sin()),-1).flatten(-2)
def rms(x):return F.rms_norm(x,(x.shape[-1],),eps=1e-6)
def forward(raw,c,w,mode='clean',transform_global=None):
    b,orig=raw.shape
    t=(orig+c.stride-1)//c.stride*c.stride
    a=np.pad(raw,((0,0),(0,t-orig)))
    prev,ix=map(torch.from_numpy,features(a,c))
    ph=phases(c,t)
    def layer(x,x0,z,j):
        key=z+str(j)
        b,l,d=x.shape
        q0,q1=w[key+'mix']
        x=q0*x+q1*x0
        q,k,v=F.linear(rms(x),w[key+'qkv']).view(b,l,3,d//64,64).permute(2,0,3,1,4)
        def rot(y):
            y=rms(y)
            a,b=y[...,:c.rotary:2],y[...,1:c.rotary:2]
            cs,sn=ph[:l,0::2],ph[:l,1::2]
            return torch.cat([torch.stack([a*cs-b*sn,b*cs+a*sn],-1).flatten(-2),y[...,c.rotary:]],-1)
        q=rot(q)*w[key+'scale'][None,:,None,None]
        k=rot(k)
        cap,offset=c.layout(z,j)
        if cap:
            pos=(torch.arange(l)+offset)//cap
            mask=(pos[:,None]==pos[None,:]).tril()
            # Independent explicit mask on short series. Avoid a large matrix for local layers.
            if l<=512:y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            else:
                segs=[0]+list(range(offset or cap,l,cap))+[l]
                y=torch.cat([F.scaled_dot_product_attention(q[:,:,lo:hi],k[:,:,lo:hi],v[:,:,lo:hi],is_causal=True)
                            for lo,hi in zip(segs,segs[1:])],dim=2)
        else:y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+F.linear(y.transpose(1,2).reshape(b,l,d),w[key+'o'])
        y=F.relu(F.linear(rms(x),w[key+'up'])).square()
        return x+F.linear(y,w[key+'dn'])
    x=w['emb'][prev]
    if c.orders and mode!='no_grams':
        gx=w['grams'][ix]
        if mode.startswith("without_"):
            n=int(mode.split("_")[-1])
            gx[:,:,c.orders.index(n)]=0.
        x=x+F.linear(gx.flatten(-2),w['mapping'])
    x0=x=rms(x)
    for j in range(c.pre):x=layer(x,x0,'m',j)
    if c.g:
        s=c.stride
        past=F.pad(rms(x),(0,0,s-1,0))[:,:t,:]
        h=h0=F.linear(past.reshape(b,-1,s*c.d),w['compress'])
        for j in range(c.gn):h=layer(h,h0,'g',j)
        u=F.linear(rms(h),w['expand']).reshape(b,t//s,s,c.d)
        if transform_global is not None:
            assert mode=='clean'
            v=transform_global(u)
            assert v.shape==u.shape
            u=v
        if mode=='shift_phase':u=u.roll(1,2)
        if mode=='same':u=u.roll(1,0)
        if mode=='once':u=u[:,:,0:1,:].expand(-1,-1,s,-1)
        if mode=='old':u=torch.cat([torch.zeros_like(u[:,:1]),u[:,:-1]],dim=1)
        if mode!='off':x=x+u.reshape(b,t,c.d)
    for j in range(c.pre,c.n):x=layer(x,x0,'m',j)
    scores=F.linear(rms(x),w['head'])
    return c.cap*(scores[:,:orig]/c.cap).tanh()
def bits(pred,target):
    return F.cross_entropy(pred.flatten(0,1),target.long().flatten(),reduction='none').reshape(target.shape)/math.log(2.)
