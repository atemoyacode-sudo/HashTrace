"""Use the genuinely held-out development documents only. No official scores here."""
from extra_data import *
def masks():
    src=HERE/'dev_masks.npz'
    tr,dev,val=data_splits()
    if src.exists():
        saved=dict(np.load(src))
        assert list(saved['dev'])==[r['sha256'] for r in dev]
        return saved
    seen,yes=mask_for([read(d) for d in dev],tr)
    base=np.cumsum([0]+[d['bytes'] for d in dev])
    no=~yes
    for x in base[:-1]:no[x:x+16]=False
    data=dict(seen=seen,no17=no,base=base,dev=[r['sha256'] for r in dev],category=np.array([r["category"] for r in dev]))
    np.savez_compressed(src,**data)
    return data
def report(path,m):
    data=np.load(path)
    b=m['base']
    u=~m['seen']
    strict=u&m['no17']
    x=data['bits'].astype(float)
    assert len(x)==len(u)
    groups={'whole':np.ones(len(x),bool),'unseen':u,'strict':strict}
    for k in CATS:groups[k]=(np.repeat(m['category']==k,np.diff(b))&u)
    print(path)
    for k,g in groups.items():
        y=data['post'].astype(float) if 'post' in data else x
        print(k,g.sum(),round(x[g].mean(),6),round(y[g].mean(),6),round((y[g]-x[g]).mean(),6))
if __name__=='__main__':
    m=masks()
    for p in sys.argv[1:]:report(p,m)
