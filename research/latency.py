"""Supplementary latency. One uninterrupted stream per document, including slow refresh steps.
The primary timing rule remains the paired 270-byte intervals in bench.py and mixbench.py.
"""
from bench import *
from mixbench import Mix,cal,configure
def describe(ns):
    x=np.asarray(ns)*.001
    return dict(n=len(x),mean_us=float(x.mean()),median_us=float(np.median(x)),
                p95_us=float(np.quantile(x,.95)),p99_us=float(np.quantile(x,.99)),max_us=float(x.max()))
def stream(eng,j,raw,post):
    state=Mix(eng,j) if post else eng.start()
    ref=state.clone().run(raw)[0]
    fn=(cal.mix_run if post else (lib.live_run if j else byte.lib.route_run))
    end=() if post or j else (None,None,None)
    ns=[0]*len(raw)
    checksum=0
    ptr=state.p
    data=[bytes([b]) for b in raw]
    for i,x in enumerate(data):
        start=time.perf_counter_ns()
        v=fn(ptr,x,1,None,*end)
        ns[i]=time.perf_counter_ns()-start
        assert v>=0;checksum+=v
    assert checksum==ref
    return ns
def main(opts):
    global cal
    cal=configure(opts.adaptive)
    cfg,w,t=load_run(opts.run,opts.partial)
    b=byte.Engine(ROOT,'Byte1',t['seed'])
    m=Machine(cfg,w)
    _,dev,val=data_splits()
    sources=dev if opts.partial else val
    assert not opts.dest.exists()
    out={'id':t['id'],'s':cfg.stride,'base_post':opts.both,'post':opts.post or opts.both,
          'pilot':opts.partial,'nbytes':opts.length,'rows':[],'script':filehash(__file__),'adaptive':opts.adaptive}
    start=time.monotonic()
    for i,key in enumerate(CATS):
        d=next(x for x in sources if x['category']==key)
        seq=read(d)[:opts.length]
        arrays=[None,None]
        for j in [i%2,1-i%2]:
            arrays[j]=stream(m if j else b,j,seq,opts.both or (j and opts.post))
        a,x=map(np.array,arrays)
        step=np.arange(1,len(x)+1)
        row=dict(category=key,id=d['doc_id'],throughput_ratio=float(a.sum()/x.sum()),
                 byte1=describe(a),trial=describe(x),ns=arrays)
        if cfg.g:
            heavy=step%cfg.stride==0
            for name,q in [('update',heavy),('other',~heavy)]:
                row[name]=describe(x[q])
                row[name]['ratio']=float(a[q].sum()/x[q].sum())
        out['rows'].append(row)
        out['seconds']=time.monotonic()-start
        write(opts.dest,out)
        print(key,round(row['throughput_ratio'],3),round(row['trial']['median_us'],1),
              round(row['trial']['p95_us'],1),round(out['seconds'],1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--post',action='store_true');p.add_argument('--both',action='store_true')
    p.add_argument('--adaptive',action='store_true')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--length',type=int,default=3456)
    main(p.parse_args())
