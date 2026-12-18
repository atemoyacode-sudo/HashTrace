"""On-device training benchmark. Disposable updates, never applied to an on-disk checkpoint.
Full Byte1 structure, with fused QKV and SwiGLU pair weights. This is not a reproduction
of the original CUDA throughput. Compare both stacks on the same Mac at 1536 bytes.
"""
from pilot import build,pack,init,init_opt,schedule,mx
from run import check_system
from config import design
from variants import variant
from corpus import sample_stream,data_splits,filehash
from local import ROOT,HERE
import time,sys,math,json,statistics,argparse,gc
import numpy as np
import mlx.nn as nn
from pathlib import Path

def byteweights(pretrained):
    import torch
    from bench import byte
    torch.manual_seed(7)
    with torch.no_grad():
        net=byte.model(ROOT,'Byte1',7) if pretrained else byte.byte1_30m().eval()
        src=net.state_dict()
        def get(*names):
            return mx.array(torch.cat([src[s] for s in names],dim=0).numpy())
        w=dict(emb=get('embed.weight'),bos=get('bos.0'),inp=get('in_proj.0.weight'),
               head=get('head.weight'),final_norm=get('stacks.0.norm.weight'))
        for j in range(10):
            beg=f'stacks.0.blocks.{j}.'
            def put(name,*args):
                w[str(j)+name]=get(*(beg+a+'.weight' for a in args))
            put('n1','norm1')
            put('qkv','attn.wq','attn.wk','attn.wv')
            put('out','attn.wo')
            put('n2','norm2')
            put('up','ffn.w_gate','ffn.w_up')
            put('down','ffn.w_down')
    assert sum(x.size for x in w.values())==30295568
    return w,net
def byteforward(w,inp,dtype=mx.bfloat16):
    b,n=inp.shape
    def linear(x,key):return x@w[key].astype(dtype).T
    def norm(x,key):return mx.fast.rms_norm(x,w[key].astype(dtype),1e-6)
    z=linear(w['emb'][inp].astype(dtype),'inp')
    t=mx.broadcast_to(w['bos'].astype(dtype),(b,1,512))
    z=mx.concatenate([t,z[:,:-1]],axis=1)
    for j in range(10):
        k=str(j)
        qkv=linear(norm(z,k+'n1'),k+'qkv')
        q,key,v=[u.reshape(b,n,8,64).transpose(0,2,1,3) for u in mx.split(qkv,3,-1)]
        def rot(u):return mx.fast.rope(u,64,traditional=True,base=10000.,scale=1.,offset=0)
        a=mx.fast.scaled_dot_product_attention(rot(q),rot(key),v,scale=.125,mask='causal')
        z=z+linear(a.transpose(0,2,1,3).reshape(b,n,512),k+'out')
        gate,up=mx.split(linear(norm(z,k+'n2'),k+'up'),2,axis=-1)
        z=z+linear(nn.silu(gate)*up,k+'down')
    return linear(norm(z,'final_norm'),'head').astype(mx.float32)
def check_baseline():
    import torch
    with mx.stream(mx.cpu),torch.inference_mode():
        w,net=byteweights(True)
        raw=next(sample_stream(data_splits()[0],384,2,1234))
        p=net(torch.from_numpy(raw).long())
        q=torch.from_numpy(np.array(byteforward(w,mx.array(raw.astype(np.int32)),mx.float32)))
        diff=(p.log_softmax(-1)-q.log_softmax(-1)).abs()
        n=int((p.argmax(-1)!=q.argmax(-1)).sum())
        print('Byte1 CPU FP32 logp max',diff.max().item(),'different argmax',n,flush=True)
        assert diff.max().item()<.003 and n==0
def byteloss(w,x):
    return nn.losses.cross_entropy(byteforward(w,x),x,reduction='mean')
def new_one():
    fun=mx.value_and_grad(byteloss)
    def step(w,o,y,scale):
        loss,g=fun(w,y)
        lr,c1,c2=scale[0],scale[1],scale[2]
        mag=mx.sqrt(sum(mx.sum(z*z) for z in g.values()))
        clip=mx.minimum(1.,1./(mag+1e-6))
        post={};st={}
        for k,p in w.items():
            grad=g[k]*clip
            m=st[k]=o[k]*.9+grad*.1
            v=st['v_'+k]=o['v_'+k]*.95+grad*grad*.05
            update=m*c1/(mx.sqrt(v*c2)+1e-8)
            decay=.1 if p.ndim==2 and k!='emb' else 0.
            post[k]=(1-lr*decay)*p-lr*update
        return post,st,loss/math.log(2)
    return mx.compile(step)
def trial(key,samples,skip):
    assert not check_system()
    mx.reset_peak_memory()
    if key=='Byte1':
        w,net=byteweights(False);del net
        op={z+k:mx.zeros_like(v) for k,v in w.items() for z in ['','v_']}
        f=new_one()
    else:
        c=design(key) if key in ('three','four','flat') else variant(key)
        assert 0<c.count()<=30000000
        w=init(c,7);op=init_opt(w);f=build(c)
    mx.eval(w,op)
    times=[];losses=[]
    for i,s in enumerate(samples,1):
        start=time.monotonic()
        if key=='Byte1':
            p=mx.array([.001*i/320,1/(1-.9**i),1/(1-.95**i)])
            w,op,val=f(w,op,mx.array(s.astype(np.int32)),p)
        else:
            p=schedule(i,24414,.016,320,.32)
            w,op,val=f(w,op,*pack(s,c),p)
        mx.eval(w,op,val)
        times.append(time.monotonic()-start)
        losses.append(val.item())
        assert math.isfinite(losses[-1]) and losses[-1]<25
        if i==1 or i==skip:print(key,i,round(times[-1],4),mx.get_peak_memory(),flush=True)
        if i%4==1:assert not check_system()
    r=dict(network=key,n_steps=len(times),skip=skip,peak=mx.get_peak_memory(),
           seconds=times,losses=losses,bps=samples[0].size/statistics.mean(times[skip:]),
           median_bps=samples[0].size/statistics.median(times[skip:]))
    print(key,'bytes/s',round(r['bps']),flush=True)
    return r
def main(a):
    assert not a.dest.exists() and a.batch in (1,2,4,8)
    check_baseline()
    tr,_,_=data_splits()
    samples=sample_stream(tr,1536,a.batch,1234)
    selected=[next(samples) for i in range(a.steps+3)]
    out={'batch':a.batch,'length':1536,'device':mx.device_info()['device_name'],
        'source':filehash(__file__),'mlx':mx.__version__,'warmup':3,'runs':[],
        'files':{name:filehash(HERE/name) for name in ('variants.py','config.py','net.py','optim.py','pilot.py')}}
    for name in a.networks:
        gc.collect();mx.clear_cache();mx.reset_peak_memory()
        r=trial(name,selected,3)
        out['runs'].append(r)
    a.dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path);p.add_argument('--networks',nargs='+',default=['Byte1','three','four','flat','Byte1'])
    p.add_argument('--batch',type=int,default=2);p.add_argument('--steps',type=int,default=12)
    main(p.parse_args())
