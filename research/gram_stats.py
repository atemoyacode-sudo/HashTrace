"""How many validation prefixes collide with unrelated training suffixes?
Analysis only, on the 15 development documents fixed before training.
"""
from corpus import data_splits,DATA,HERE,filehash,np,json,Path,CATS
from dev_compare import masks
import subprocess,sys
def results():
    tr,dev,_=data_splits()
    m=masks()
    paths=['Q'+str(DATA/r['file']) for r in dev]+['T'+str(DATA/r['file']) for r in tr]
    out=subprocess.run([str(HERE/'gram_stats')],input=('\n'.join(paths)+'\n').encode(),stdout=subprocess.PIPE,check=True).stdout
    n=len(m['seen'])
    scores=np.frombuffer(out,dtype=np.uint32).reshape(6,2,n)
    assert (scores[:,0]<=scores[:,1]).all()
    cat=np.repeat(m['category'],np.diff(m['base']))
    u=~m['seen']
    strict=u&m['no17']
    parts={'unseen':u,'strict':strict,**{k:strict&(cat==k) for k in CATS}}
    data={}
    for order,(exact,all_rows) in zip([2,3,4,5,6,8],scores):
        rp=exact.astype(float)/np.maximum(all_rows,1)
        data[order]={}
        for key,idx in parts.items():
            v=idx.copy()
            for a in m['base'][:-1]:v[a:a+order]=False
            data[order][key]=dict(total=int(v.sum()),coverage=float((exact[v]>0).mean()),
                purity_mean=float(rp[v].mean()),purity_median=float(np.median(rp[v])),
                dominated=float((rp[v]<.5).mean()),mean_exact_count=float(exact[v].mean()))
        p=data[order]['strict']
        print(order,*(round(p[k],5) for k in ['coverage','purity_mean','purity_median','dominated']),flush=True)
    return dict(split='train/dev',prog=filehash(__file__),source=filehash(HERE/'gram_stats.cpp'),data=data)
if __name__=='__main__':
    p=Path(sys.argv[1]);assert not p.exists()
    p.write_text(json.dumps(results(),indent=2,allow_nan=False)+'\n')
