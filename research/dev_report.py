"""Verify each model identity and compare only on the 15 train-split development documents."""
import json,argparse
from pathlib import Path
from corpus import CATS,HERE,filehash,data_splits
from dev_compare import masks
from evaluate import resample
import numpy as np
def compare(names,filename):
    m=masks();u=~m['seen']
    strict=u&m['no17'];docs=data_splits()[1]
    assert int(u.sum())==1089009 and int(strict.sum())==767644
    cat=m['category'];base=m['base']
    subset={'all':np.ones(len(u),bool),'unseen':u,'strict':strict}
    for k in CATS:subset[k]=np.repeat(cat==k,np.diff(base))&u
    results={};first=None
    print('model','params','mode','whole','unseen','strict','code','ja','en','delta-v-first','95% CI')
    for label in names:
        run=HERE/'trials'/label
        desc=json.loads((run/'run.json').read_text())
        v=json.loads((run/(filename+'.json')).read_text())
        raw=np.load(run/(filename+'.npz'))
        assert v['split']=='dev' and v['docs']==[d['doc_id'] for d in docs]
        assert v['id']==desc['id'] and v['bytes']==len(u)
        if filename=='devfull':
            done=json.loads((run/'complete.json').read_text())
            assert v['weights']==done['sha']==filehash(run/'weights.safetensors')
            assert done['bytes']==299999232
        metrics=dict(params=v['parameters'],seed=v['seed'],id=v['id'],weights=v['weights'],
                     bytes=v['bytes'],file=filehash(run/(filename+'.npz')))
        q={k:raw[k].astype(float) for k in raw.files}
        if first is None:first=q
        for mode in q:
            x=q[mode]
            assert np.isfinite(x).all() and len(x)==len(u)
            row={k:float(x[s].mean())for k,s in subset.items()}
            vs=resample(x-first[mode],u,base,cat)
            print(label,v['parameters'],mode,*(f'{s:.6f}' for s in row.values()),round(vs['delta'],6),np.round(vs['ci'],6))
            metrics[mode]=dict(values=row,vs_first=vs)
            if mode=='adapt':
                effect=resample(x-q['post'],u,base,cat)
                metrics['adapt_vs_post']=effect
                print('  adaptation gain',round(effect['delta'],6),effect['wins'],'wins')
        results[label]=metrics
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+');p.add_argument('--filename',default='devfull')
    p.add_argument('--dest',type=Path)
    a=p.parse_args();result=compare(a.names,a.filename)
    if a.dest:
        assert not a.dest.exists()
        a.dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
