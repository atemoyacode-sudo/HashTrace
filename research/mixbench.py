"""Timings for exactly the model that emits the posterior predictive distribution."""
from bench import *
from history import correct as original_correct
def configure(use_adaptive=False):
    global cal,correct,library
    library='adaptmix.dylib' if use_adaptive else 'calibrated.dylib'
    cal=C.CDLL(str(HERE/library))
    for name,ret,args in [('mix_base',P,[P]),('mix_trial',P,[P]),('mix_clone',P,[P]),('mix_free',None,[P]),
                          ('mix_size',C.c_long,[]),('mix_run',I,[P,B,I,P])]:
        fn=getattr(cal,name);fn.restype=ret;fn.argtypes=args
    if use_adaptive:
        from adapt_test import process
        def correct(x,z,trace=True):
            assert trace
            loss,p=process(x,z,True)
            return loss[:,-1],p,loss
    else:correct=original_correct
    return cal
configure()
class Mix:
    def __init__(self,engine,j,p=None):
        self.p=None
        self.engine=engine;self.j=j
        if p is None:
            raw=engine.start()
            p=(cal.mix_trial if j else cal.mix_base)(raw.p)
        if not p:raise RuntimeError('mix init')
        self.p=p
    def clone(self):return Mix(self.engine,self.j,cal.mix_clone(self.p))
    def __del__(self):
        if self.p:cal.mix_free(self.p)
    def run(self,seq,trace=False):
        a=np.empty((len(seq),257),'f') if trace else None
        val=cal.mix_run(self.p,seq,len(seq),a.ctypes.data if trace else None)
        assert val>=0
        return val,a
def test(engine,j,seq,expected):
    a=Mix(engine,j)
    code,y=a.run(seq,True)
    assert code==int(y.argmax(-1).sum())
    assert np.isfinite(y).all() and y.min()>0 and np.allclose(y.sum(-1),1,atol=2e-6)
    plain=engine.start().run(seq,True)[1]
    # Compare both against the separate FP32 batch reference and the postprocessor run after C++.
    q=correct(seq,expected.numpy(),True)[1]
    cpp=correct(seq,plain,True)[1]
    assert np.array_equal(cpp,y)
    rlog=float(np.abs(np.log(q)-np.log(y)).max())
    where=np.flatnonzero(q.argmax(-1)!=y.argmax(-1))
    return dict(positions=len(seq),logp_error=rlog,mismatches=where.tolist(),implementation_exact=True)
@torch.inference_mode()
def main(args):
    configure(args.adaptive)
    c,w,h=load_run(args.run,args.partial)
    assert not args.out.exists()
    base=byte.Engine(ROOT,'Byte1',h['seed'])
    trial=Machine(c,w)
    r=byte.model(ROOT,'Byte1',h['seed'])
    _,dev,val=data_splits()
    report=dict(id=h['id'],mixed=args.both,adaptive=args.adaptive,trial_params=c.count(),base_params=base.params,
        weights=filehash(args.run/('resume.safetensors' if args.partial else 'weights.safetensors')),
        extra_bytes=cal.mix_size(),source={p.name:filehash(p) for p in [HERE/'history.hpp',HERE/'calibrated.cpp',
             HERE/'stream.cpp',HERE/'mixbench.py',HERE/library,HERE/'adaptive.hpp',SPEED/'stream.dylib',SPEED/'stream.cc']},
        pilot=args.pilot,runs=[])
    start=time.monotonic()
    for p in args.prefix:
        for cat in args.cats:
            d=next(v for v in (dev if args.pilot else val) if v['category']==cat)
            seq=read(d)[:p+270]
            assert len(seq)==p+270
            x=torch.tensor(list(seq))[None]
            ref=r(x)[0];pred=forward(np.frombuffer(seq,np.uint8)[None],c,w)[0]
            if args.both:basecheck=test(base,0,seq,ref)
            else:
                y=torch.from_numpy(base.start().run(seq,True)[1])
                basecheck=dict(positions=len(seq),logp_error=float((y.log_softmax(-1)-ref.log_softmax(-1)).abs().max()),
                               mismatches=torch.nonzero(y.argmax(-1)!=ref.argmax(-1)).flatten().tolist())
            checks=[basecheck,test(trial,1,seq,pred)]
            pair=[Mix(base,0) if args.both else base.start(),Mix(trial,1)]
            for st in pair:st.run(seq[:p])
            tail=seq[p:]
            codes=[z.clone().run(tail)[0] for z in pair]
            warm,reps=(1,3) if args.pilot else ((5,30) if p==2592 else (2,7))
            ns=[[],[]]
            for i in range(warm+reps):
                for j in (i%2,1-i%2):
                    st=pair[j].clone()
                    fn=cal.mix_run if j or args.both else byte.lib.route_run
                    extra=() if j or args.both else (None,None,None)
                    t=time.perf_counter_ns()
                    code=fn(st.p,tail,len(tail),None,*extra)
                    took=time.perf_counter_ns()-t
                    assert code==codes[j]
                    del st
                    if i>=warm:ns[j].append(took)
            a,b=np.array(ns)
            row=dict(prefix=p,category=cat,doc_id=d['doc_id'],warm=warm,reps=reps,ns=ns,speed=ci(a/b),
                     us=(np.median(ns,axis=1)/270000).tolist(),min_ratio=float(np.min(a/b)),verify=checks)
            report['runs'].append(row)
            report['elapsed']=time.monotonic()-start
            write(args.out,report)
            print(p,cat,round(row['speed'][0],3),round(row['min_ratio'],3),checks,flush=True)
            assert all(v['logp_error']<.002 and not v['mismatches'] for v in checks)
    q=np.concatenate([np.array(z['ns'][0])/z['ns'][1] for z in report['runs']])
    report.update(min_avg=min(z['speed'][0] for z in report['runs']),min_round=float(q.min()),n_under=int((q<6).sum()),measurements=len(q))
    write(args.out,report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--pilot',action='store_true');p.add_argument('--partial',action='store_true')
    p.add_argument('--both',action='store_true')
    p.add_argument('--adaptive',action='store_true')
    p.add_argument('--prefix',type=int,nargs='+',default=[256,1024,2592])
    p.add_argument('--cats',nargs='+',default=list(CATS))
    main(p.parse_args())
