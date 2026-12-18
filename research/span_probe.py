"""Hold out the last 384 bytes. Keep the 768 bytes immediately before them intact.
Measure old-context utility separately from a context replacement. Controlled graph intervention
only on dev data. Crossed activations need not be on the trained data manifold.
"""
from pathlib import Path
from reference import load_run,torch,forward,bits,np,json
from corpus import data_splits,get_numpy,CATS,filehash
import time,argparse
@torch.inference_mode()
def run(a):
    c,w,cfg=load_run(a.run,a.partial)
    assert not a.dest.exists()
    assert 2304%c.local==0 and 2304%(c.stride*c.global_window)==0
    assert not any(j<c.pre for j in c.distant)
    assert c.pre<=2
    torch.set_num_threads(a.threads)
    dev=data_splits()[1]
    n=a.windows
    start=time.monotonic()
    all_data={}
    for key in CATS:
        docs=[get_numpy(r) for r in dev if r['category']==key]
        assert len(docs)==5 and all(len(d)>=3456*n for d in docs)
        for j in range(n):
            x=np.stack([r[3456*j:3456*(j+1)] for r in docs])
            z=x.copy();z[:,:2304]=np.roll(x[:,:2304],1,axis=0)
            assert np.array_equal(z[:,2304:],x[:,2304:])
            ref=torch.from_numpy(x[:,-384:])
            states={}
            def check(tag,q,fn=None):
                def intervene(u):
                    if fn is None:
                        if tag in ['clean','swap']:states[tag]=u
                        return u
                    return fn(u)
                y=bits(forward(q,c,w,transform_global=intervene)[:,-384:],ref).mean(1).numpy()
                all_data.setdefault(tag,[]).append(y)
                return y
            clean=check('clean',x)
            swap=check('swap',z)
            short=check('short',x[:,2304:])
            if c.g:
                only_u=check('swap_slow',x,lambda _:states['swap'])
                only_x=check('swap_fast',z,lambda _:states['clean'])
                cut=2688//c.stride
                recent=check('late_slow',x,lambda u:torch.cat([u[:,:cut],states['swap'][:,cut:]],dim=1))
                slow=.5*((only_u-clean)+(swap-only_x))
                fast=.5*((only_x-clean)+(swap-only_u))
                assert np.max(np.abs(slow+fast-(swap-clean)))<1e-5
                for tag,v in [('slow_contribution',slow),('fast_contribution',fast)]:
                    all_data.setdefault(tag,[]).append(v)
            print(key,j+1,round(float(swap.mean()-clean.mean()),5),
                  round(float(short.mean()-clean.mean()),5),round(time.monotonic()-start,1),flush=True)
    summaries={}
    for k,v in all_data.items():
        d=np.stack(v).reshape(3,n,5).astype(float)
        if k.endswith('contribution'):delta=d
        else:delta=d-np.stack(all_data['clean']).reshape(3,n,5)
        summaries[k]=dict(mean=float(d.mean()),delta=float(delta.mean()),
                          doc_delta=delta.mean(1).flatten().tolist(),
                          category_delta={cat:float(delta[i].mean()) for i,cat in enumerate(CATS)})
    info=dict(id=cfg['id'],partial=a.partial,source=filehash(__file__),network=cfg['network'],
              split='dev',bytes=3*5*n*384,seed=cfg['seed'],values=summaries)
    a.dest.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print({k:round(v['delta'],6) for k,v in summaries.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--threads',type=int,default=3);p.add_argument('--windows',type=int,default=3)
    run(p.parse_args())
