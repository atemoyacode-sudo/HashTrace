"""Matched Byte1 FP32 streaming comparison. No input available to the decoder beyond t."""
import time, argparse, statistics, sys, platform
from decode import *
from local import ROOT,SPEED
from corpus import read,data_splits,CATS
sys.path.insert(0,str(SPEED))
import decoder as byte
sys.path.insert(0,str(HERE))  # The shared decoder also prepends directories containing evaluate.py.
def write(p,out):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def ci(xs):
    rng=np.random.default_rng(231217)
    m=np.log(xs)
    return float(np.exp(m.mean())),*np.exp(np.quantile(rng.choice(m,(10000,len(m))).mean(1),[.025,.975])).tolist()
def bench(args):
    run=args.run
    c,w,h=load_run(run,args.partial)
    assert not args.out.exists()
    seed=h['seed']
    ref=byte.Engine(ROOT,'Byte1',seed)
    model=byte.model(ROOT,'Byte1',seed)
    assert ref.params==30295568
    trial=Machine(c,w)
    train,dev,val=data_splits()
    sources={k:next(d for d in (dev if args.pilot else val) if d['category']==k) for k in CATS}
    if not args.pilot:assert all(sources[k]['doc_id']==k+'-val-0000' for k in CATS)
    sequences={k:read(d) for k,d in sources.items()}
    outfile=args.out
    meta={'trial':h,'weights':filehash(run/('resume.safetensors' if args.partial else 'weights.safetensors')),
          'base':filehash(ROOT/f'gpu_30m/full/Byte1_w512x10_s{seed}_lr1e-3.pt'),'base_params':ref.params,
          'hardware':platform.machine(),'torch':str(torch.__version__),'threads':torch.get_num_threads(),
          'pilot':args.pilot,'files':{f.name:filehash(f) for f in [HERE/'bench.py',HERE/'stream.cpp',HERE/'stream.dylib',
                    HERE/'reference.py',HERE/'decode.py',SPEED/'stream.dylib',SPEED/'stream.cc',SPEED.parents[1]/'next/fast.cc']}}
    out=dict(meta=meta,runs=[])
    start=time.monotonic()
    for p in args.prefix:
        for cat in args.cats:
            seq=sequences[cat][:p+270]
            x=torch.tensor(list(seq))[None]
            assert len(seq)==p+270
            engines=[ref,trial]
            states=[e.start() for e in engines]
            verify=[]
            for j,st in enumerate(states):
                _,y=st.clone().run(seq,True)[:2]
                r=forward(np.frombuffer(seq,np.uint8)[None],c,w)[0] if j else model(x)[0]
                err=(torch.from_numpy(y).log_softmax(-1)-r.log_softmax(-1)).abs().amax(1)
                diff=np.nonzero(r.argmax(-1).numpy()!=y.argmax(-1))[0]
                verify.append(dict(n=p+270,max_error=float(err.max()),mismatch=diff.tolist()))
                st.run(seq[:p])
            tail=seq[p:]
            codes=[s.clone().run(tail)[0] for s in states]
            C=states[1].clone()
            a=C.count();C.run(tail);b=C.count()
            assert b[0]-a[0]==270 and (b[1]-a[1]==((p+270)//c.stride-p//c.stride if c.g else 0))
            warm,reps=(1,3) if args.pilot else ((5,30) if p==2592 else (2,7))
            ns=[[],[]]
            for i in range(warm+reps):
                for j in (i%2,1-i%2):
                    st=states[j].clone()
                    fn=lib.live_run if j else byte.lib.route_run
                    extra=() if j else (None,None,None)
                    t=time.perf_counter_ns()
                    code=fn(st.p,tail,270,None,*extra)
                    took=time.perf_counter_ns()-t
                    assert code==codes[j]
                    del st
                    if i>=warm:ns[j].append(took)
            va,vb=np.array(ns)
            row=dict(prefix=p,category=cat,doc_id=sources[cat]['doc_id'],warm=warm,reps=reps,ns=ns,speed=ci(va/vb),
                     us=np.median(ns,axis=1).tolist(),min_ratio=float(np.min(va/vb)),verify=verify,calls=b[1]-a[1])
            row['us']=[t/270000 for t in row['us']]
            out['runs'].append(row)
            out['elapsed']=time.monotonic()-start
            write(outfile,out)
            print(cat,p,round(row['speed'][0],3),round(row['min_ratio'],3),[round(t,1) for t in row['us']],verify,round(out['elapsed'],1),flush=True)
            assert all(v['max_error']<.002 and not v['mismatch'] for v in verify),verify
    r=out['runs']
    out['min_avg']=min(x['speed'][0] for x in r)
    q=np.concatenate([np.array(x['ns'][0])/x['ns'][1] for x in r])
    out.update(min_round=float(q.min()),n_under=int((q<6).sum()),measurements=len(q))
    write(outfile,out)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('run',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--partial',action='store_true')
    a.add_argument('--pilot',action='store_true')
    a.add_argument('--prefix',nargs='+',type=int,default=[256,1024,2592])
    a.add_argument('--cats',nargs='+',default=list(CATS))
    with torch.inference_mode():bench(a.parse_args())
