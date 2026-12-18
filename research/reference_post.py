"""Recompute Byte1 on exactly the held-out windows, with and without the shared calibration."""
from evaluate import paired,bits,windows,byte1,read,data_splits,CATS,MASK
from bench import byte,ROOT,HERE,torch,np,json,Path,time,filehash,argparse
from history import correct

def report(y,yp,ref,refp,m):
    cat,base=m['category'],m['base']
    u=~m['seen']
    masks=dict(all=np.ones(len(y),bool),unseen=u,strict=u&m['no17'],seen=m['seen'],no17=m['no17'])
    for k in CATS:
        masks[k]=u&np.repeat(cat==k,np.diff(base))
    assert masks['unseen'].sum()==879699 and masks['strict'].sum()==616384
    return {k:paired(x,t,base,cat,masks) for k,x,t in (
        ('raw',y,ref),('post',yp,ref),('both',yp,refp),('plain_vs_post',y,refp),
        ('candidate_gain',yp,y),('reference_gain',refp,ref))}

@torch.inference_mode()
def run(args):
    path=args.dest
    assert not path.exists() and not path.with_suffix('.npz').exists()
    ref,pos=byte1(args.seed)
    model=byte.model(ROOT,'Byte1',args.seed)
    assert not model.training and sum(q.numel() for q in model.parameters())==30295568
    m=np.load(MASK)
    base=m['base']
    docs=data_splits()[-1]
    assert np.array_equal(base,np.cumsum([0]+[d['bytes'] for d in docs]))
    assert list(m['category'])==[d['category'] for d in docs]
    torch.set_num_threads(args.threads)
    before=time.monotonic()
    y=np.full(len(ref),np.nan);yp=y.copy()
    hits=np.zeros_like(y,np.int32)
    n=0
    for j,d in enumerate(docs):
        a=read(d)
        for s,l,r in windows(len(a)):
            raw=a[s:r]
            x=torch.from_numpy(np.frombuffer(raw,np.uint8).copy()).long()[None]
            pred=model(x)
            assert pred.shape==(1,len(raw),257)
            idx=slice(base[j]+l,base[j]+r)
            y[idx]=bits(pred,x)[0,l-s:].numpy()
            yp[idx]=correct(raw,pred[0].numpy())[l-s:]
            assert np.array_equal(pos[idx],np.arange(l-s,r-s))
            hits[idx]+=1;n+=1
        print(j+1,d['doc_id'],n,round(time.monotonic()-before,1),flush=True)
    assert n==358 and (hits==1).all() and np.isfinite(yp).all()
    err=np.abs(y-ref)
    print('archive comparison',np.max(err),np.mean(err),np.mean(y-ref),flush=True)
    assert np.max(err)<.003 and abs(np.mean(y-ref))<.000001
    score=report(y,yp,ref,yp,m)['reference_gain']
    result=dict(seed=args.seed,code=filehash(Path(__file__)),matching_windows=n,bytes=len(ref),
        weights=filehash(ROOT/f'gpu_30m/full/Byte1_w512x10_s{args.seed}_lr1e-3.pt'),
        history=filehash(HERE/'history.hpp'),engine=filehash(HERE/'history.dylib'),
        max_abs_difference=float(err.max()),signed_difference=float((y-ref).mean()),
        seconds=time.monotonic()-before,post_effect=score)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(path.with_suffix('.npz'),bits=y.astype('f'),post=yp.astype('f'))
    print('unseen',score['unseen'])
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--threads',type=int,default=4)
    run(parser.parse_args())
