"""Local equivalence of data schedule, per-position forward, backprop and interrupted training."""
from pathlib import Path
import sys,tempfile
CLOUD=Path(__file__).resolve().parent
sys.path.insert(0,str(CLOUD.parent))
from config import asdict,design
from variants import variant
from cloud.src import learn as q
from reference import torch,np,forward,bits,F
from corpus import data_splits,sample_stream,sha,small_dev
from safetensors import safe_open

def verify():
    torch.set_num_threads(2)
    tr,dev,info=q.unpack(CLOUD/'ds/code.bin')
    src,check,_=data_splits()
    assert np.array_equal(dev,small_dev(check,1536,32))
    a=q.stream(tr,1536,8);b=sample_stream(src,1536,8)
    for i in range(24414):
        u=next(a);v=next(b)
        assert np.array_equal(u,v)
        if i in (0,1999,24413):print('identical input',i+1,sha(u),flush=True)
    for k in ['flat','four','three','flat4x','flatplain']:
        c=design(k) if k in ['flat','three','four'] else variant(k)
        w=q.init(c,7,'cpu')
        raw=u[:1,:768].copy()
        y=torch.from_numpy(raw).int()
        ref=forward(raw,c,w)
        manual=q.forward(w,y,q.rotary(c,768,'cpu',torch.float32),c,torch.float32)
        absdiff=(ref-manual).abs().max().item()
        assert absdiff<.0001
        a=F.cross_entropy(manual[0],y[0].long())
        b=F.cross_entropy(ref[0],y[0].long())
        g=torch.autograd.grad(a,list(w.values()))
        h=torch.autograd.grad(b,list(w.values()))
        for p,r in zip(g,h):torch.testing.assert_close(p,r,atol=.00001,rtol=.0001)
        print(k,'forward',round(absdiff,8),'gradients',max(float((p-r).abs().max()) for p,r in zip(g,h)),flush=True)
        del w,ref,manual,g,h,a,b
def restart():
    c=design('small');source=CLOUD/'ds/code.bin'
    rows,dev,info=q.unpack(source)
    with tempfile.TemporaryDirectory() as tmp:
        main=Path(tmp)/'full';part=Path(tmp)/'part';last=Path(tmp)/'last'
        common=dict(shape=asdict(c),key='small',seed=7,pilot=False,graph=False)
        for dest,it,s in [(main,4,None),(part,2,None),(last,4,part)]:
            q.train(dict(**common,dest=str(dest),resume=s,steps=it),c,'cpu',torch.float32,rows,dev,info)
        with safe_open(main/'resume.safetensors',framework='pt') as f,safe_open(last/'resume.safetensors',framework='pt') as g:
            assert sorted(f.keys())==sorted(g.keys())
            assert all(torch.equal(f.get_tensor(k),g.get_tensor(k)) for k in f.keys())
        print('exact restart, optimizer and weights OK')
if __name__=='__main__':
    verify()
    restart()
