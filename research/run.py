"""Run one MLX experiment. Every checkpoint is restartable and tied to a data+code signature."""
import time,sys,json,signal,resource,shutil,platform,re,math,os,subprocess,hashlib,argparse
from pathlib import Path
import numpy as np
from local import HERE,DATA
from config import Design, design, asdict
from corpus import data_splits,sample_stream,small_dev,filehash
from net import mx, init, loss
from pilot import pack,build
from optim import init_opt,schedule

stop=None
def halt(sig,frame):
    global stop
    stop='signal '+str(sig)
def check_system():
    usage=shutil.disk_usage(HERE)
    if usage.free<1_100_000_000:return 'disk'
    power=subprocess.check_output(['/usr/bin/pmset','-g','batt'],text=True)
    if 'AC Power' not in power:return 'battery'
    s=subprocess.check_output(['/usr/bin/vm_stat'],text=True)
    wired=int(re.search(r'Pages wired down:\s*(\d+)',s)[1])*int(re.search('page size of (\\d+)',s)[1])
    if wired>16_000_000_000:return 'wired'
    if mx.get_peak_memory()>5_500_000_000:return 'gpu'
def safe_json(p,obj):
    s=p.with_suffix('.tmp')
    s.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    s.replace(p)
def store(p,cfg,w,o,step,elapsed):
    if shutil.disk_usage(HERE).free<700_000_000:raise RuntimeError('insufficient disk')
    a={**w,**{'opt.'+k:v for k,v in o.items()}}
    tmp=p.with_suffix('.tmp.safetensors')
    mx.save_safetensors(str(tmp),a,metadata={'step':str(step),'id':cfg['id'],'elapsed':str(elapsed)})
    from safetensors import safe_open
    with safe_open(str(tmp),framework='np') as f:
        assert set(f.keys())==set(a) and int(f.metadata()['step'])==step
        for k,v in a.items():assert tuple(f.get_slice(k).get_shape())==v.shape
    tmp.replace(p)
def dataset(args,train):
    return sample_stream(train,args.length,args.batch,args.data_seed)
def evaluate(w,b,c):
    groups=[]
    for code in np.split(b,3):
        vals=[]
        for row in np.array_split(code,max(1,len(code)//4)):
            vals.append(loss(w,*pack(row,c),c).item()/math.log(2.))
        groups.append(float(np.mean(vals)))
    return np.mean(groups).item(),groups
def run():
    global stop
    parser=argparse.ArgumentParser()
    parser.add_argument('design')
    parser.add_argument('path',type=Path)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--data-seed',type=int,default=1234)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--length',type=int,default=1536)
    parser.add_argument('--budget',type=int,default=300000000)
    parser.add_argument('--steps',type=int)
    parser.add_argument('--lr',type=float,default=.016)
    parser.add_argument('--warm',type=int,default=320)
    parser.add_argument('--flat',type=float,default=.32)
    parser.add_argument('--limit',type=int,default=12600)
    parser.add_argument('--eval-every',type=int,default=1000)
    parser.add_argument('--save-every',type=int,default=2000)
    parser.add_argument('--from-weights',type=Path)
    args=parser.parse_args()
    path=args.path.resolve()
    path.mkdir(exist_ok=True,parents=True)
    assert not (path/'complete.json').exists()
    c=design(args.design)
    train,dev,_=data_splits()
    steps=args.budget//(args.length*args.batch)
    finish=min(steps,args.steps or steps)
    files=['config.py','net.py','pilot.py','optim.py','run.py','corpus.py','local.py']
    cfg=dict(shape=asdict(c),params=c.count(),batch=args.batch,length=args.length,steps=steps,
        lr=args.lr,warm=args.warm,flat=args.flat,seed=args.seed,data_seed=args.data_seed,
        device=mx.device_info()['device_name'],mlx=mx.__version__,numpy=np.__version__,python=platform.python_version(),
        code={p:filehash(HERE/p) for p in files},manifest=filehash(DATA/'manifest.json'),
        initial=filehash(args.from_weights) if args.from_weights else None,
        train_docs=len(train),dev=[x['doc_id'] for x in dev],network=args.design)
    cfg['id']=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    log=path/'log.jsonl'
    ck=path/'resume.safetensors'
    print('start',json.dumps(cfg),flush=True)
    start=time.monotonic()
    elapsed=0.
    def wall():return time.monotonic()-start
    def write(**v):
        s=json.dumps(v,allow_nan=False)
        print(s,flush=True)
        with log.open('a') as f:f.write(s+'\n')
    assert not check_system(),check_system()
    if (path/'run.json').exists():
        assert ck.exists() and json.loads((path/'run.json').read_text())['id']==cfg['id'],'resume mismatch'
    else:
        assert not log.exists() and not ck.exists()
        safe_json(path/'run.json',cfg)
    stream=dataset(args,train)
    check=small_dev(dev,args.length,32)
    sample=next(stream)
    print('data',sample.shape,sample.dtype,hashlib.sha256(sample).hexdigest(),flush=True)
    begin=0
    w=init(c,args.seed)
    expected={k:v.shape for k,v in w.items()}
    if ck.exists():
        a,meta=mx.load(str(ck),return_metadata=True)
        assert meta['id']==cfg['id']
        begin=int(meta['step'])
        elapsed=float(meta['elapsed'])
        assert 0<begin<finish
        for _ in range(begin-1):next(stream)
        w={k:v for k,v in a.items() if not k.startswith('opt.')}
        o={k[4:]:v for k,v in a.items() if k.startswith('opt.')}
        assert {k:v.shape for k,v in o.items()}=={k:v.shape for k,v in init_opt(w).items()}
        del a
        # Drop lines after the last durable checkpoint (including any partial write).
        old=log.read_text().splitlines()
        kept=[]
        for line in old:
            try:row=json.loads(line)
            except json.JSONDecodeError:break
            if row['step']>begin:break
            kept.append(line)
        log.write_text(''.join(x+'\n' for x in kept))
    else:
        if args.from_weights:w=mx.load(str(args.from_weights))
        o=init_opt(w)
    assert {k:v.shape for k,v in w.items()}==expected and c.count()<=30_000_000
    mx.eval(w,o)
    mx.reset_peak_memory()
    before=evaluate(w,np.concatenate([s[:4] for s in np.split(check,3)]),c)
    assert np.isfinite(before[0]) and .15<before[0]<10,before
    write(step=begin,initial_check=before,elapsed=elapsed+wall())
    f=build(c)
    values=[]
    base=time.monotonic()
    for t in range(begin+1,finish+1):
        x=sample if t==1 else next(stream)
        w,o,l=f(w,o,*pack(x,c),schedule(t,steps,args.lr,args.warm,args.flat))
        mx.eval(l,w,o)
        v=l.item()
        if not math.isfinite(v) or v>25:raise ValueError((t,v))
        values.append(v)
        if t%100==0 or t==1 or t==finish or stop:
            row=dict(step=t,bytes=t*args.batch*args.length,bpb=float(np.mean(values)),elapsed=elapsed+wall(),
                bps=len(values)*args.batch*args.length/(time.monotonic()-base),gpu_peak=mx.get_peak_memory(),
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,free=shutil.disk_usage(HERE).free)
            if t%args.eval_every==0 or t==finish:
                row['dev'],row['by_cat']=evaluate(w,check,c)
                if not .2<row['dev']<12:raise RuntimeError(row)
            write(**row)
            values.clear()
            base=time.monotonic()
        if t%100==0:stop=stop or check_system()
        if wall()>args.limit:stop='time'
        if t<steps and (t%args.save_every==0 or t==finish or stop):
            store(ck,cfg,w,o,t,elapsed+wall())
            if stop:raise SystemExit('paused at '+str(t)+' '+str(stop))
    if finish==steps:
        assert all(mx.isfinite(v).all().item() for v in w.values())
        p=path/'weights.safetensors'
        store(p,cfg,w,{},steps,elapsed+wall())
        saved=mx.load(str(p))
        assert all(mx.array_equal(saved[k],a).item() for k,a in w.items())
        safe_json(path/'complete.json',dict(sha=filehash(p),id=cfg['id'],**row))
        if ck.exists():ck.unlink()
    print('finished',finish,'of',steps,elapsed+wall(),flush=True)
if __name__=='__main__':
    for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:signal.signal(sig,halt)
    run()
