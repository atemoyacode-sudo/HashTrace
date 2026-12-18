"""PyTorch backend for the byte models. No external packages or Internet required."""
import os,math,time,json,random,hashlib,signal,struct,sys,gc,tarfile,contextlib,argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import asdict
from config import Design,features

MANIFEST='b0c53563bbcc84211c42ea231b9783cbe525a967eacf1b538deb32e9a77a2a58'
TRAIN='4b570604fc5bbbe1ed71cd7053c17cc331b1beabee4da937f538b98594689664'
DEV='509464f24b4706816b5501d0b785845c6cae032158a2c5b44e490ce2a895ee01'
STOP=False
def sha(x):return hashlib.sha256(x).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(1<<20),b''): h.update(a)
    return h.hexdigest()
def unpack(src):
    with tarfile.open(src,'r:gz') as f:
        assert f.getnames()==['docs.bin','monitor.bin','corpus.json']
        train=f.extractfile('docs.bin').read()
        monitor=f.extractfile('monitor.bin').read()
        info=json.loads(f.extractfile('corpus.json').read())
    assert sha(train)==info['train_sha']==TRAIN and sha(monitor)==info['small_sha']==DEV
    assert info['source']==MANIFEST and len(info['dev'])==15
    lens=info['train_lengths'];assert sum(lens)==len(train)==209035696 and len(lens)==2658
    train=np.frombuffer(train,np.uint8)
    monitor=np.frombuffer(monitor,np.uint8).reshape(96,1536)
    rows=np.split(train,np.cumsum(lens)[:-1])
    return rows,monitor,info
def stream(rows,L,batch,seed=1234):
    rng=np.random.default_rng(seed)
    buf=[]
    while True:
        picks=[]
        for j,x in enumerate(rows):
            offset=int(rng.integers(0,L))
            picks.extend((j,t) for t in range(offset,len(x)-L+1,L))
        rng.shuffle(picks)
        for j,t in picks:
            buf.append(rows[j][t:t+L])
            if len(buf)==batch:
                yield np.stack(buf)
                buf.clear()
def init(c,seed,device):
    g=torch.Generator().manual_seed(seed)
    w={}
    def mat(k,r,col,scale=1.,std=None):
        w[k]=torch.randn(r,col,generator=g)*((scale/math.sqrt(col)) if std is None else std)
    def stack(z):
        d,f,n,_,_=c.sizes(z)
        for j in range(n):
            key=z+str(j)
            mat(key+'qkv',3*d,d)
            mat(key+'o',d,d,.1)
            mat(key+'up',f,d,.78)
            mat(key+'dn',d,f,.1)
            w[key+'mix']=torch.tensor([1.,0.])
            w[key+'scale']=torch.full((d//64,),float(c.init_q))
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
    assert sum(x.numel() for x in w.values())==c.count()<=30000000
    return {k:x.to(device).requires_grad_() for k,x in w.items()}

def encode(y,c):
    # Signed int64 arithmetic modulo 2**64. Replace the two right shifts by logical shifts.
    t=y.shape[1]
    prev=F.pad(y[:,:-1],(1,0),value=256)
    if not c.orders:return prev,None
    old=F.pad(y.to(torch.int64),(8,0))
    seq=0;ids=[]
    for j in range(max(c.orders)):
        seq=seq|(old[:,7-j:t+7-j]<<(8*j))
        if j+1 in c.orders:
            v=seq*(0x9E3779B97F4A7C15-2**64)
            v=v^((v>>29)&((1<<35)-1))
            v=v*(0xD6E8FEB86659FD93-2**64)
            v=v^((v>>32)&((1<<32)-1))
            ids.append(((v&(c.rows-1))+c.rows*len(ids)).int())
    return prev,torch.stack(ids,dim=2)
def rotary(c,L,device,dtype):
    f=torch.arange(0,c.rotary,2,dtype=torch.float32)
    t=torch.arange(L,dtype=torch.float32)[:,None]*torch.exp(-f*math.log(c.theta)/c.rotary)
    return torch.stack((t.cos(),t.sin()),-1).to(device=device,dtype=dtype)
def forward(w,raw,ph,c,dtype):
    b,t=raw.shape
    assert t%c.stride==0
    p,i=encode(raw,c)
    def linear(x,key):return F.linear(x,w[key].to(dtype))
    def rms(v):return F.rms_norm(v,(v.shape[-1],),eps=1e-6)
    def layer(x,x0,z,j):
        b,l,d=x.shape
        key=z+str(j)
        g=w[key+'mix'].to(dtype)
        x=g[0]*x+g[1]*x0
        q,k,v=linear(rms(x),key+'qkv').view(b,l,3,d//64,64).permute(2,0,3,1,4).unbind(0)
        def rot(a):
            a=rms(a)
            part=a[...,:c.rotary].reshape(*a.shape[:-1],-1,2)
            r,s=part.unbind(-1)
            cs,sn=ph[:l].unbind(-1)
            pair=torch.stack([r*cs-s*sn,r*sn+s*cs],-1)
            return torch.cat((pair.flatten(-2),a[...,c.rotary:]),-1)
        q=rot(q)*w[key+'scale'].to(dtype)[None,:,None,None];k=rot(k)
        cap,off=c.layout(z,j)
        def att(q,k,v):
            return F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2)
        if not cap or l<=cap-off:y=att(q,k,v).reshape(b,l,d)
        else:
            parts=[]
            if off:parts.append(att(*(a[:,:,:off] for a in (q,k,v))).reshape(b,off,d))
            n=(l-off)//cap;end=off+n*cap
            if n:
                def blocks(a):
                    return a[:,:,off:end].reshape(b,d//64,n,cap,64).transpose(1,2).reshape(b*n,d//64,cap,64)
                parts.append(att(*(blocks(a) for a in (q,k,v))).reshape(b,n*cap,d))
            if end<l:parts.append(att(*(a[:,:,end:] for a in (q,k,v))).reshape(b,l-end,d))
            y=torch.cat(parts,dim=1)
        x=x+linear(y,key+'o')
        return x+linear(F.relu(linear(rms(x),key+'up')).square(),key+'dn')
    x=F.embedding(p,w['emb']).to(dtype)
    if c.orders:
        gx=F.embedding(i,w['grams']).to(dtype).reshape(b,t,-1)
        x=x+linear(gx,'mapping')
    x=x0=rms(x)
    for j in range(c.pre):x=layer(x,x0,'m',j)
    if c.g:
        s=c.stride
        source=F.pad(rms(x[:,:t-s+1]),(0,0,s-1,0)).reshape(b,t//s,s*c.d)
        h=h0=linear(source,'compress')
        for j in range(c.gn):h=layer(h,h0,'g',j)
        x=x+linear(rms(h),'expand').reshape(b,t,c.d)
    for j in range(c.pre,c.n):x=layer(x,x0,'m',j)
    z=linear(rms(x),'head').float()
    return c.cap*torch.tanh(z/c.cap)
def loss(w,y,ph,c,dt):
    q=forward(w,y,ph,c,dt)
    return F.cross_entropy(q.flatten(0,1),y.long().flatten())
def group(k,x):
    if k in ('emb','head','grams'):return k
    if x.ndim<2:return 'vector'
    return 'muon'
def new_opt(w):
    a={}
    for k,x in w.items():
        a[k]=torch.zeros_like(x)
        if group(k,x)!='muon':a['v_'+k]=torch.zeros_like(x)
    return a
def schedule(t,total,lr=.016,warm=320,flat=.32):
    sc=min(1.,t/warm)*(.075+.925*(1.-max(0.,(t/total-flat)/(1.-flat))))
    return [sc,sc*lr,.85+.10*min(1.,t/400.),1/(1-.9**t),1/(1-.97**t)]
def polar(g,dt):
    # Batch same-size matrices to reduce small matrix launch overhead.
    flip=g.shape[-2]>g.shape[-1]
    z=g.transpose(-1,-2) if flip else g
    z=(z*torch.rsqrt(z.square().sum((-1,-2),keepdim=True)+1e-14)).to(dt)
    for _ in range(5):
        a=z@z.transpose(-1,-2)
        b=torch.baddbmm(a,a,a,beta=-4.775,alpha=2.0315)
        z=torch.baddbmm(z,b,z,beta=3.4445)
    return z.transpose(-1,-2) if flip else z
@torch.no_grad()
def update(w,opt,hyp,dt,gradscale):
    sc,lr,mu,c1,c2=hyp.unbind()
    rates={'emb':.023,'grams':.004,'head':.004,'vector':.006}
    buckets={}
    for k,x in w.items():
        typ=group(k,x)
        g=x.grad
        assert g is not None
        if gradscale!=1.:g.mul_(1./gradscale)
        if typ=='muon':
            buckets.setdefault(tuple(x.shape),[]).append(k)
        else:
            m=opt[k];s=opt['v_'+k]
            m.mul_(.9).add_(g,alpha=.1);s.mul_(.97).addcmul_(g,g,value=.03)
            den=torch.sqrt(s*c2).add_(1.e-8)
            u=(m*(c1*sc*rates[typ])).div_(den)
            if typ!='vector':x.mul_(1.-sc*(.025*rates[typ]))
            x.sub_(u)
    for shape,names in buckets.items():
        grads=torch.stack([w[k].grad for k in names])
        old=torch.stack([opt[k] for k in names])
        v=old*mu+grads*(1.-mu)
        h=polar(grads*(1.-mu)+v*mu,dt)
        wp=(torch.stack([w[k] for k in names])*(1.-.035*lr)-
            h.float()*(lr*max(1.,math.sqrt(shape[0]/shape[1]))))
        for k,x,y in zip(names,wp.unbind(),v.unbind()):w[k].copy_(x);opt[k].copy_(y)
def atomic(path,payload):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def store(path,state,meta):
    # Minimal safetensors writer, no executable checkpoint payload.
    header={'__metadata__':{k:str(v) for k,v in meta.items()}}
    start=0
    for k,v in state.items():
        assert v.dtype==torch.float32
        nb=4*v.numel()
        header[k]=dict(dtype='F32',shape=list(v.shape),data_offsets=[start,start+nb])
        start+=nb
    h=json.dumps(header,separators=(',',':')).encode()
    h+=b' '*((-len(h))%8)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as dest:
        dest.write(struct.pack('<Q',len(h)));dest.write(h)
        for p in state.values():
            a=p.detach().float().cpu().contiguous().numpy()
            assert np.isfinite(a).all()
            dest.write(a.tobytes())
    assert tmp.stat().st_size==8+len(h)+start
    tmp.replace(path)
def read_state(path,device):
    out={}
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];assert size<1_000_000
        info=json.loads(f.read(size))
        meta=info.pop('__metadata__')
        for k,v in info.items():
            a,b=v['data_offsets'];assert v['dtype']=='F32'
            f.seek(8+size+a);buf=bytearray(f.read(b-a));assert len(buf)==b-a
            out[k]=torch.frombuffer(buf,dtype=torch.float32).reshape(v['shape']).to(device)
    return out,meta

class Engine:
    def __init__(self,w,opt,c,b,dt,device,graph):
        self.w=w;self.opt=opt;self.c=c;self.b=b;self.dt=dt;self.device=device
        self.x=torch.zeros((b,1536),dtype=torch.int32,device=device)
        self.hyp=torch.ones(5,device=device)
        self.ph=rotary(c,1536,device,dt)
        self.gradscale=512. if dt==torch.float16 else 1.
        self.capture=graph
        self.graph=None
        self.k=0
    def do_step(self):
        for p in self.w.values():p.grad=None
        self.loss=loss(self.w,self.x,self.ph,self.c,self.dt)
        (self.loss*self.gradscale).backward()
        update(self.w,self.opt,self.hyp,self.dt,self.gradscale)
    def step(self,batch,t,total):
        self.x.copy_(torch.from_numpy(batch))
        self.hyp.copy_(torch.tensor(schedule(t,total),dtype=torch.float32,device='cpu'))
        self.k+=1
        if self.capture and self.k>=4:
            if self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):self.do_step()
            self.graph.replay()
        else:self.do_step()
        value=self.loss.item()/math.log(2)
        if not math.isfinite(value) or value>=30:raise RuntimeError(f'loss={value} step={t}')
        return value
    @torch.no_grad()
    def evaluate(self,v,count=32):
        result=[]
        for part in np.split(v,3):
            values=[]
            for i in range(0,count,min(4,self.b)):
                a=part[i:min(i+min(4,self.b),count)].copy()
                x=torch.from_numpy(a).to(self.device,torch.int32)
                values.append(loss(self.w,x,self.ph,self.c,self.dt).item()/math.log(2))
            result.append(float(np.mean(values)))
        assert np.isfinite(result).all()
        return float(np.mean(result)),result

def peak(cpu):return 0 if cpu else torch.cuda.max_memory_allocated()
@torch.no_grad()
def verify(w,c,dt,device):
    raw=np.random.default_rng(55).integers(0,256,(2,384),dtype=np.uint8)
    def run(x,dtype):
        data=torch.from_numpy(x).to(device,torch.int32)
        ph=rotary(c,x.shape[1],device,dtype)
        a,b=encode(data,c)
        p,i=features(x,c)
        assert np.array_equal(a.cpu().numpy(),p)
        if c.orders:assert np.array_equal(b.cpu().numpy(),i)
        return forward(w,data,ph,c,dtype)
    s=run(raw,dt)
    for j in [0,1,95,192,263]:
        a=raw.copy();a[:,j:]^=127
        r=run(a,dt)
        assert torch.equal(s[:,:j+1],r[:,:j+1]) and not torch.equal(s[:,j+1:],r[:,j+1:])
    fp=run(raw,torch.float32)
    a=F.cross_entropy(s.flatten(0,1),torch.from_numpy(raw.astype(np.int64)).flatten().to(device))
    b=F.cross_entropy(fp.flatten(0,1),torch.from_numpy(raw.astype(np.int64)).flatten().to(device))
    assert abs(a.item()-b.item())<.02
    y=torch.arange(257,device=device)
    f=F.one_hot(y,257).float()
    assert F.cross_entropy(f*24,y).item()<.00001 and F.cross_entropy(-f*24,y).item()>24
    assert abs(F.cross_entropy(f*0,y).item()-math.log(257))<1e-5
    print('causality, hashes, cross-entropy, visibility OK',a.item(),b.item(),flush=True)

def pilot(args,c,device,dt,data,dev):
    dest=Path(args['dest']);dest.mkdir(exist_ok=True,parents=True)
    cpu=device=='cpu'
    bs=[1] if cpu else [1,2,4,8,16]
    trials=[]
    ceiling=0 if cpu else torch.cuda.get_device_properties(0).total_memory
    for b in bs:
        gc.collect()
        if not cpu:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        w=init(c,args['seed'],device)
        if b==1:verify(w,c,dt,device)
        o=new_opt(w)
        eng=Engine(w,o,c,b,dt,device,not cpu and args.get('graph',True))
        batches=stream(data,1536,b)
        times=[];vals=[]
        steps=5 if cpu else (28 if b==8 else 10)
        for t in range(1,steps+1):
            before=time.monotonic()
            raw=next(batches)
            v=eng.step(raw,t,24414)
            times.append(time.monotonic()-before)
            vals.append(v)
            if t in (1,4,steps):
                print('pilot',args['key'],b,t,'BPB',round(v,5),'seconds',round(times[-1],4),'peak',peak(cpu),flush=True)
        dur=np.mean(times[4:])
        report=dict(batch=b,steps=steps,speed=float(1536*b/dur),peak=peak(cpu),losses=vals,times=times)
        if b==8 or cpu:
            report['dev']=eng.evaluate(dev,1 if cpu else 4)
            path=dest/'pilot_test.safetensors'
            store(path,w,{'id':'pilot','step':steps})
            a,meta=read_state(path,'cpu')
            assert all(torch.equal(v.detach().cpu(),a[k])for k,v in w.items())
            assert meta['id']=='pilot'
            report['save_reload']=True
            path.unlink()
            del a
        print('timing',b,round(report['speed']),report['peak'],flush=True)
        trials.append(report)
        atomic(dest/'pilot.json',dict(key=args['key'],params=c.count(),precision=str(dt),
                                     trials=trials,capacity=ceiling,model=str(torch.cuda.get_device_name(0)) if not cpu else 'cpu'))
        del eng,w,o,batches
        if b>=8 and len(trials)>1 and (report['speed']<=trials[-2]['speed'] or report['peak']>.42*ceiling):break
    assert cpu or any(x['batch']==8 and x.get('save_reload') for x in trials)
    return trials

def train(args,c,device,dt,data,dev,info):
    global STOP
    dest=Path(args['dest']);dest.mkdir(exist_ok=True,parents=True)
    cpu=device=='cpu'
    b=8;L=1536;steps=300000000//(L*b)
    final=args.get('steps',steps)
    assert 0<final<=steps and not (dest/'complete.json').exists()
    cfg=dict(shape=asdict(c),params=c.count(),batch=b,length=L,steps=steps,lr=.016,warm=320,flat=.32,
        seed=args['seed'],data_seed=1234,device=torch.cuda.get_device_name(0) if not cpu else 'cpu',
        torch=str(torch.__version__),cuda=torch.version.cuda,precision=str(dt),numpy=np.__version__,
        code={name:filehash(Path(__file__).parent/name) for name in ['learn.py','config.py']},
        graph=args.get('graph',True),manifest=MANIFEST,initial=None,
        train_docs=len(data),dev=info['dev'],network=args['key'])
    cfg['id']=sha(json.dumps(cfg,sort_keys=True).encode())
    start=time.monotonic();elapsed=0.;begin=0
    def wall():return elapsed+time.monotonic()-start
    def log(row):
        line=json.dumps(row,allow_nan=False)
        with (dest/'log.jsonl').open('a') as f:f.write(line+'\n')
        print(line,flush=True)
    inputs=stream(data,L,b,1234)
    w=init(c,args['seed'],device)
    o=new_opt(w)
    if args.get('resume'):
        src=Path(args['resume'])
        assert json.loads((src/'run.json').read_text())['id']==cfg['id']
        state,meta=read_state(src/'resume.safetensors',device)
        assert meta['id']==cfg['id']
        begin=int(meta['step']);elapsed=float(meta['elapsed']);assert 0<begin<final
        for k,p in w.items():p.data.copy_(state[k])
        for k,p in o.items():p.copy_(state['opt.'+k])
        del state
        for _ in range(begin):next(inputs)
        keep=[]
        for line in (src/'log.jsonl').read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:break
            if r['step']<=begin:keep.append(line)
        (dest/'log.jsonl').write_text(''.join(s+'\n' for s in keep))
    atomic(dest/'run.json',cfg)
    eng=Engine(w,o,c,b,dt,device,not cpu and args.get('graph',True))
    verify(w,c,dt,device)
    check=eng.evaluate(dev,1 if cpu else 4)
    assert .1<check[0]<10
    log(dict(step=begin,initial_check=check,elapsed=wall()))
    vals=[];tick=time.monotonic()
    for t in range(begin+1,final+1):
        arr=next(inputs)
        if t==begin+1:print('input',t,sha(arr),flush=True)
        v=eng.step(arr,t,steps)
        vals.append(v)
        if t%100==0 or t in (begin+1,final) or STOP:
            row=dict(step=t,bytes=t*b*L,bpb=float(np.mean(vals)),elapsed=wall(),gpu_peak=peak(cpu),
                bps=len(vals)*b*L/(time.monotonic()-tick))
            if not cpu and (t%1000==0 or t==final):row['dev'],row['by_cat']=eng.evaluate(dev)
            log(row)
            vals=[];tick=time.monotonic()
        if t<steps and (t%4000==0 or t==final or STOP):
            store(dest/'resume.safetensors',{**w,**{'opt.'+k:p for k,p in o.items()}},
                dict(id=cfg['id'],step=t,elapsed=wall()))
            if STOP or t==final:
                print('partial',t,flush=True)
                return False
    path=dest/'weights.safetensors'
    store(path,w,dict(id=cfg['id'],step=steps,elapsed=wall()))
    saved,meta=read_state(path,'cpu')
    assert all(torch.equal(p.detach().cpu(),saved[k]) for k,p in w.items())
    atomic(dest/'complete.json',dict(id=cfg['id'],sha=filehash(path),**row))
    ck=dest/'resume.safetensors'
    if ck.exists():ck.unlink()
    print('complete',args['key'],args['seed'],steps,round(wall()),flush=True)
    return True
def halt(signum,frame):
    global STOP
    STOP=True
def main(args):
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    torch.set_num_threads(2)
    c=Design.load(args['shape'])
    assert c.count()<=30_000_000
    cpu=args.get('cpu',False)
    device='cpu' if cpu else 'cuda'
    if not cpu:
        assert torch.cuda.is_available()
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False
        print('GPU',torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),flush=True)
    dt=torch.float32 if cpu else (torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16)
    print('env',sys.version,torch.__version__,np.__version__,torch.version.cuda,args['key'],c.count(),dt,flush=True)
    data,dev,info=unpack(args['data'])
    print('data',len(data),len(info['dev']),TRAIN,sha(next(stream(data,1536,8))),flush=True)
    ctx=contextlib.nullcontext() if cpu else torch.cuda.stream(torch.cuda.Stream())
    with ctx:
        if args['pilot']:pilot(args,c,device,dt,data,dev)
        else:train(args,c,device,dt,data,dev,info)
if __name__=='__main__':main(json.loads(sys.argv[1]))

