"""Paired scoring of a locked candidate and Byte1. The default is the fresh holdout."""
import sys
from evaluate import *
from extra_data import load
from local import ROOT,SPEED
sys.path.insert(0,str(SPEED))
import decoder as db
sys.path.insert(0,str(HERE))

@torch.inference_mode()
def compare(args):
    c,w,cfg=load_run(args.run)
    if args.official:
        docs=data_splits()[2]
        seq=[read(d) for d in docs]
        m=dict(np.load(MASK))
    else:docs,seq,m=load()
    assert not args.dest.exists() and not args.dest.with_suffix('.npz').exists()
    base=m['base']
    groups=np.array([x['category'] for x in docs])
    idx=~m['seen']
    assert len(idx)==base[-1] and len(docs)==(13 if args.official else 18)
    assert np.array_equal(base,np.cumsum([0]+list(map(len,seq))))
    assert all(sha(x)==d['sha256'] for d,x in zip(docs,seq))
    v=cfg['seed']
    ref=db.model(ROOT,'Byte1',v)
    assert sum(p.numel() for p in ref.parameters())==30295568
    masks={'all':np.ones(len(idx),bool),'unseen':idx,'strict':idx&m['no17']}
    for k in CATS:masks[k]=idx&np.repeat(groups==k,np.diff(base))
    r=np.full(len(idx),np.nan);y=r.copy();rp=r.copy();yp=r.copy()
    if args.post:
        from history import correct
    if args.adaptive:
        assert args.post
        from adapt_test import process
        ra=r.copy();ya=r.copy()
    pos=np.zeros(len(idx),np.int32);nw=0
    counts=np.zeros(len(idx),np.uint8)
    torch.set_num_threads(args.threads)
    start=time.monotonic()
    for j,a in enumerate(seq):
        for i,l,b in windows(len(a)):
            x=np.frombuffer(a[i:b],np.uint8)[None,:].copy()
            n=torch.from_numpy(x).long()
            block=slice(base[j]+l,base[j]+b)
            pos[block]=np.arange(l-i,b-i);nw+=1
            raw=ref(n)
            r[block]=bits(raw,n)[0,l-i:].numpy()
            logit=forward(x,c,w)
            y[block]=bits(logit,n)[0,l-i:].numpy()
            if args.post:
                rp[block]=correct(a[i:b],raw[0].numpy())[l-i:]
                yp[block]=correct(a[i:b],logit[0].numpy())[l-i:]
            if args.adaptive:
                for scores,target,target0 in [(raw,ra,rp),(logit,ya,yp)]:
                    online=process(a[i:b],scores[0].numpy())[l-i:]
                    np.testing.assert_allclose(online[:,0],target0[block],atol=2e-6)
                    target[block]=online[:,-1]
            counts[block]+=1
        print(j+1,len(a),'seconds',round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(r).all() and np.isfinite(y).all() and (counts==1).all()
    score=paired(y,r,base,groups,masks)
    source=cfg['manifest'] if args.official else filehash(HERE/'independent/sources.json')
    result=dict(id=cfg['id'],weights=filehash(args.run/'weights.safetensors'),reference_seed=v,
                source_split=source,split='val' if args.official else 'fresh',n=len(y),post=args.post,
                adaptive=args.adaptive,results=score,windows=nw)
    if args.official:
        orig,where=byte1(v)
        assert nw==358 and np.array_equal(pos,where) and np.array_equal(groups,m['category'])
        assert idx.sum()==879699 and (idx&m['no17']).sum()==616384
        assert np.max(np.abs(orig-r))<.003 and abs(np.mean(orig-r))<1.e-6
        result.update(reference_mean_diff=float((orig-r).mean()),reference_max_diff=float(np.max(np.abs(orig-r))))
        if args.post:
            archived=np.load(HERE/'baseline'/f's{v}.npz')['post']
            assert np.max(np.abs(rp-archived))<.003 and abs(np.mean(rp-archived))<1e-6
    result.update(code=filehash(Path(__file__)),reference_weights=filehash(
        ROOT/f'gpu_30m/full/Byte1_w512x10_s{v}_lr1e-3.pt'),seconds=time.monotonic()-start)
    extra={}
    if args.post:
        assert np.isfinite(rp).all() and np.isfinite(yp).all()
        result.update(both=paired(yp,rp,base,groups,masks),trial_post=paired(yp,r,base,groups,masks),
                      plain_vs_post=paired(y,rp,base,groups,masks),history=filehash(HERE/'history.hpp'))
        extra=dict(post=yp.astype('f'),ref_post=rp.astype('f'))
    if args.adaptive:
        assert np.isfinite(ra).all() and np.isfinite(ya).all()
        result.update(adapt_both=paired(ya,ra,base,groups,masks),adapt_trial=paired(ya,r,base,groups,masks),
                      adapt_history=filehash(HERE/'adaptive.hpp'))
        extra.update(adapt=ya.astype('f'),ref_adapt=ra.astype('f'))
    args.dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(args.dest.with_suffix('.npz'),y=y.astype('f'),ref=r.astype('f'),**extra)
    print('finished',score['unseen'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--post',action='store_true')
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--official',action='store_true')
    parser.add_argument('--threads',type=int,default=6)
    compare(parser.parse_args())
