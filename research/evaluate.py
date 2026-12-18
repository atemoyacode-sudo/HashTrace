"""Exact paired evaluation. Defaults to looking only at the development set."""
from reference import *
from corpus import CATS, data_splits, byte1, windows, read, sha, MASK
from local import HERE
import argparse,time

def summarize(x,a):
    return float(x[a].astype(float).mean())
def resample(v,idx,base,cat,seed=20261217):
    den=np.add.reduceat(idx.astype(np.int64),base[:-1])
    diff=np.add.reduceat(np.where(idx,v,0.),base[:-1])
    rng=np.random.default_rng(seed)
    ix=np.hstack([rng.choice(s,(20000,len(s))) for k in CATS for s in (np.flatnonzero(cat==k),)])
    draws=diff[ix].sum(1)/den[ix].sum(1)
    return dict(delta=float(diff.sum()/den.sum()),ci=np.quantile(draws,[.025,.975]).tolist(),
                wins=int((diff<0).sum()),per_doc=(diff/den).tolist())
def paired(y,ref,base,cat,masks):
    ans={}
    for key,idx in masks.items():
        row=dict(n=int(idx.sum()),bpb=summarize(y,idx),reference=summarize(ref,idx))
        if key in ('all','unseen','strict','no17'):
            row.update(resample(y-ref,idx,base,cat))
            assert abs(row['bpb']-row['reference']-row['delta'])<1.e-8
        ans[key]=row
    return ans
def evaluate(c,w,cfg,docs,final,device,post=None,adaptive=None):
    if device=='live':
        from decode import Machine
        stream=Machine(c,w)
    base=np.cumsum([0]+[d['bytes'] for d in docs])
    cat=np.array([d['category'] for d in docs])
    y=np.full(base[-1],np.nan);yp=y.copy();ya=y.copy()
    hits=np.zeros_like(y,np.uint8)
    pos=np.zeros_like(y,np.int32)
    if final:
        assert len(docs)==13 and base[-1]==923058
        m=np.load(MASK)
        assert np.array_equal(base,m['base']) and np.array_equal(cat,m['category'])
        ref,winpos=byte1(cfg['seed'])
        assert np.isfinite(ref).all()
        assert m['seen'].dtype==bool and m['no17'].dtype==bool
    now=time.monotonic();n=0
    for j,d in enumerate(docs):
        a=read(d)
        for s,l,r in windows(len(a)):
            buf=a[s:r]
            ar=np.frombuffer(buf,np.uint8)[None].copy()
            if device=='live':pred=torch.from_numpy(stream.start().run(buf,True)[1])[None]
            else:pred=forward(ar,c,w)
            assert pred.shape==(1,r-s,257)
            val=bits(pred,torch.from_numpy(ar))[0].double().numpy()
            loc=slice(base[j]+l,base[j]+r)
            assert len(val)==len(buf)
            y[loc]=val[l-s:]
            if adaptive:
                u=adaptive(buf,pred[0].numpy())
                assert u.shape==(len(val),7)
                yp[loc]=u[l-s:,0]
                ya[loc]=u[l-s:,-1]
            elif post:
                u=post(buf,pred[0].numpy())
                assert u.shape==val.shape
                yp[loc]=u[l-s:]
            pos[loc]=np.arange(l-s,r-s)
            hits[loc]+=1
            n+=1
        print(j+1,d['doc_id'],n,'elapsed',round(time.monotonic()-now,1),flush=True)
    assert np.isfinite(y).all() and np.all(hits==1) and (y>=0).all()
    if post:assert np.isfinite(yp).all()
    if adaptive:assert np.isfinite(ya).all() and np.isfinite(yp).all()
    if not final:
        masks={'all':np.ones(len(y),bool)}
        ans=dict(bpb=float(y.mean()),per_doc=[float(y[l:r].mean()) for l,r in zip(base,base[1:])],
                 by_cat={k:summarize(y,np.repeat(cat==k,np.diff(base))) for k in CATS})
        if post:ans.update(post=paired(yp,y,base,cat,masks))
        if adaptive:ans.update(adapt=paired(ya,yp,base,cat,masks))
    else:
        assert n==358 and np.array_equal(pos,winpos)
        masks=dict(all=np.ones(len(y),bool),unseen=~m['seen'],strict=~m['seen']&m['no17'],seen=m['seen'],no17=m['no17'])
        assert masks['unseen'].sum()==879699 and masks['strict'].sum()==616384
        for k in CATS:masks[k]=np.repeat(cat==k,np.diff(base))&masks['unseen']
        for t in range(c.stride):masks['phase'+str(t)]=(pos%c.stride==t)&masks['unseen']
        ans=paired(y,ref,base,cat,masks)
        if post:ans.update(post=paired(yp,ref,base,cat,masks))
        if adaptive:ans.update(adapt=paired(ya,ref,base,cat,masks))
    return dict(windows=n,docs=[d['doc_id'] for d in docs],bytes=int(len(y)),elapsed=time.monotonic()-now,result=ans),y,yp,ya
def main(args):
    c,w,cfg=load_run(args.run,args.partial)
    out=args.output
    assert not out.exists() and not out.with_suffix('.npz').exists()
    train,dev,val=data_splits()
    assert cfg['dev']==[d['doc_id'] for d in dev]
    assert not (args.final and args.partial)
    post=None
    if args.post:
        from history import correct
        post=correct
    online=None
    if args.adaptive:
        assert args.post
        from adapt_test import process
        online=process
    torch.set_num_threads(args.threads)
    ans,y,yp,ya=evaluate(c,w,cfg,val if args.final else dev,args.final,args.device,post,online)
    ans.update(id=cfg['id'],seed=cfg['seed'],parameters=c.count(),device=args.device,
               weights=filehash(args.run/('resume.safetensors' if args.partial else 'weights.safetensors')),
               code=filehash(Path(__file__)),split='val' if args.final else 'dev')
    out.write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
    extra={'post':yp.astype(np.float32)} if post else {}
    if online:extra.update(adapt=ya.astype(np.float32))
    np.savez_compressed(out.with_suffix('.npz'),bits=y.astype(np.float32),**extra)
    print(json.dumps(ans['result'],ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--final',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--threads',type=int,default=5)
    p.add_argument('--post',action='store_true')
    p.add_argument('--adaptive',action='store_true')
    p.add_argument('--device',choices=['live','batched'],default='batched')
    with torch.inference_mode():main(p.parse_args())
