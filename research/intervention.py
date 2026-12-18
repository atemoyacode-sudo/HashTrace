"""Perturb one source of information while keeping the target bytes fixed.
Exploratory only. Uses training split dev data. Not a runnable forecasting method.
"""
from reference import *
from corpus import data_splits,small_dev,filehash
import time,sys
from local import HERE
@torch.inference_mode()
def main(run,dst,partial=False):
    t0=time.monotonic()
    torch.set_num_threads(4)
    c,w,cfg=load_run(run,partial)
    train,dev,val=data_splits()
    assert not Path(dst).exists()
    perturb=forward
    # Match a window to a different document from the same category. Do not swap
    # between consecutive chunks of the same source.
    from corpus import get_numpy,CATS
    batches=[]
    for k in CATS:
        rows=[get_numpy(d) for d in dev if d['category']==k]
        for start in [0,1536,3072,4608]:
            assert all(len(x)>=start+1536 for x in rows)
            batches.append(np.stack([x[start:start+1536] for x in rows]))
    cols=['clean','no_grams']+(['off','same','shift_phase','once','old'] if c.g else [])+['without_'+str(n) for n in c.orders]
    stats={}
    base=[]
    for x in batches:base.append(bits(forward(x,c,w),torch.from_numpy(x)))
    for name in cols:
        ys=[]
        for i,x in enumerate(batches):
            y=bits(perturb(x,c,w,name),torch.from_numpy(x))
            if name=='clean':torch.testing.assert_close(y,base[i])
            ys.append(y)
        u=torch.stack(ys).float()
        stats[name]=dict(bpb=float(u.mean()),delta=float((u-torch.stack(base)).mean()),cat=u.reshape(3,-1).mean(1).tolist(),
            phase=u.reshape(-1,c.stride).mean(0).tolist())
        print(name,stats[name]['bpb'],stats[name]['delta'],time.monotonic()-t0,flush=True)
    ans={'id':cfg['id'],'split':'dev','bytes':sum(x.size for x in batches),'counts':len(batches)*5,
         'docs':cfg['dev'],'stats':stats,'partial':partial,'code':filehash(__file__)}
    Path(dst).write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main(sys.argv[1],sys.argv[2],'--partial' in sys.argv)
