"""Single-stream byte generation and scoring on Apple Silicon. No training corpus required.
Build predict.dylib with ./build_predict.sh. Needs numpy and safetensors.
"""
import os
for _k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import ctypes as ct
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from safetensors import safe_open
from config import Design

BASE=Path(__file__).resolve().parent
LIMIT=3456
OVERLAP=864
def lib():
    l=ct.CDLL(str(BASE/'predict.dylib'))
    P,I,B=ct.c_void_p,ct.c_int,ct.c_char_p
    for name,ret,arg in [('reader_new',P,[P,P,I,I]),('reader_free',None,[P]),
                         ('reader_next',I,[P,P]),('reader_accept',I,[P,B,I,P])]:
        f=getattr(l,name);f.argtypes=arg;f.restype=ret
    return l
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rotation(c):
    f=np.arange(0,c.rotary,2,dtype=np.float32)
    pos=np.arange(LIMIT+1,dtype=np.float32)[:,None]
    t=pos*np.exp(-f*np.float32(math.log(c.theta))/np.float32(c.rotary))
    return np.stack([np.cos(t),np.sin(t)],axis=2).reshape(LIMIT+1,c.rotary)
def layout(c):
    if (not 64<=c.d<=512 or c.d%64 or not 0<=c.g<=512 or c.g%64 or not 0<c.f<=2048 or
        not 0<=c.gf<=2048 or (c.g and not c.gf) or not 0<=c.pre<c.n<=30 or not 0<=c.gn<=30 or
        not 0<c.stride<=8 or not 1<=c.sub<=256 or not 256<=c.rows<=2**20 or
        not 0<c.rotary<=64 or c.rotary%2 or c.theta!=10000 or c.cap!=24 or
        not 0<c.local<=LIMIT or not 0<c.global_window<=LIMIT or
        tuple(sorted(set(c.orders)))!=c.orders or any(i<1 or i>8 for i in c.orders) or
        any(i<0 or i>=c.n for i in c.distant) or any(i<0 or i>=c.gn for i in c.far) or
        not 0<c.count()<=30_000_000):
        raise ValueError('unsupported model layout')
    mask=lambda a:sum(1<<i for i in set(a))
    return np.array([c.d,c.f,c.n,c.pre,c.stride,c.g,c.gf,c.gn,c.local,mask(c.distant),
                     c.global_window,mask(c.far),len(c.orders),c.rows,c.sub,c.rotary,
                     mask([i-1 for i in c.orders]),round(c.cap*1000)],dtype=np.int32)
def tensors(c):
    out={'emb':(257,c.d),'head':(257,c.d)}
    if c.orders:
        out.update(grams=(len(c.orders)*c.rows,c.sub),mapping=(c.d,len(c.orders)*c.sub))
    for k in ('m','g'):
        d,f,n,_,_=c.sizes(k)
        if k=='g' and c.g:
            out.update(compress=(c.g,c.d*c.stride),expand=(c.d*c.stride,c.g))
        for j in range(n):
            suffix=dict(qkv=(3*d,d),o=(d,d),up=(f,d),dn=(d,f),mix=(2,),scale=(d//64,))
            out.update({k+str(j)+name:v for name,v in suffix.items()})
    return out
class Model:
    def __init__(self,path,*,partial=False):
        path=Path(path)
        cfg=json.loads((path/'run.json').read_text())
        c=self.spec=Design.load(cfg['shape'])
        self.cfg=layout(c)
        if not partial:
            src=path/'weights.safetensors'
            done=json.loads((path/'complete.json').read_text())
            if done['id']!=cfg['id'] or sha(src)!=done['sha']:raise ValueError('wrong checkpoint')
        else:src=path/'resume.safetensors'
        parts=tensors(c)
        with safe_open(str(src),framework='np') as f:
            if f.metadata()['id']!=cfg['id']:raise ValueError('configuration mismatch')
            if set(parts)!={k for k in f.keys() if not k.startswith('opt.')}:raise ValueError('unknown weights')
            data=[]
            for name,shape in parts.items():
                a=f.get_tensor(name)
                if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():
                    raise ValueError(name)
                data.append(a.reshape(-1))
            if (path/'rotation.npy').exists():
                pos=np.load(path/'rotation.npy',allow_pickle=False)
                np.testing.assert_allclose(pos,rotation(c),rtol=0,atol=.0006)
            else:pos=rotation(c)
            self.w=np.concatenate(data+[pos.astype(np.float32).reshape(-1)])
        if self.w.size!=c.count()+(LIMIT+1)*c.rotary:raise ValueError('size')
        self.lib=lib()
    def session(self,post=False):return Session(self,post)
    def score(self,data,post=False):
        ctx=self.session(post)
        try:return ctx.accept(data,True)
        finally:ctx.close()

class Session:
    def __init__(self,model,post):
        self.model,self.post,self.p=model,post,None
        self.restart()
    def close(self):
        if self.p:
            self.model.lib.reader_free(self.p);self.p=None
    def __del__(self):self.close()
    def restart(self):
        self.close()
        a=self.model
        self.p=a.lib.reader_new(a.cfg.ctypes.data,a.w.ctypes.data,a.w.size,int(self.post))
        if not self.p:raise RuntimeError('inference initialization failed')
        self.data=bytearray()
    def rollover(self):
        if len(self.data)==LIMIT:
            keep=bytes(self.data[-OVERLAP:])
            self.restart()
            self.accept(keep)
    def next(self):
        self.rollover()
        y=np.empty(257,dtype=np.float32)
        n=self.model.lib.reader_next(self.p,y.ctypes.data)
        if n!=len(self.data):raise RuntimeError('state mismatch')
        return y
    def accept(self,raw,score=False):
        if not isinstance(raw,bytes):raise TypeError('expected bytes')
        out=np.empty(len(raw),dtype=np.float64) if score else None
        i=0
        while i<len(raw):
            self.rollover()
            q=raw[i:i+LIMIT-len(self.data)]
            n=self.model.lib.reader_accept(self.p,q,len(q),out[i:].ctypes.data if score else None)
            if n!=len(self.data)+len(q):raise RuntimeError('state mismatch')
            self.data.extend(q)
            i+=len(q)
        return out
    def generate(self,length,temp=.85,seed=7):
        if temp<0 or not np.isfinite(temp) or length<0:raise ValueError('sampling parameters')
        rng=np.random.default_rng(seed)
        out=bytearray()
        for j in range(length):
            p=self.next().astype(float)
            if temp==0:b=int(np.argmax(p))
            else:
                p=(p/p.max())**(1/temp)
                b=int(rng.choice(len(p),p=p/p.sum()))
            if b==256:break
            out.append(b)
            self.accept(bytes([b]))
        return bytes(out)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--score',type=Path,help='file to score in bits per byte')
    src.add_argument('--prompt',type=str,help='UTF-8 prefix for generation')
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--post',action='store_const',const=1,default=0,help='enable window-only posterior calibration')
    opt.add_argument('--adaptive',action='store_const',const=2,dest='post',help='also adapt the output layer within the current window')
    p.add_argument('--temperature',type=float,default=.85)
    p.add_argument('--bytes',type=int,default=120)
    p.add_argument('--seed',type=int,default=7)
    args=p.parse_args()
    args.post=args.post or 0
    model=Model(args.model)
    if args.score is not None:
        raw=args.score.read_bytes()
        if not raw:raise ValueError('empty file')
        score=model.score(raw,args.post)
        print(json.dumps(dict(bytes=len(score),bpb=float(score.mean()),post=args.post)))
    else:
        session=model.session(args.post)
        session.accept(args.prompt.encode('utf-8'))
        result=session.generate(args.bytes,args.temperature,args.seed)
        print(json.dumps(dict(prefix=args.prompt,completion=result.decode('utf-8','replace'),
                              n_bytes=len(result),hex=result.hex()),ensure_ascii=False))
if __name__=='__main__':main()
