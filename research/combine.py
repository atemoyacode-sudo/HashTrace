"""Combine paired per-byte losses, never predictions, over one or more initialization seeds."""
from evaluate import resample
from corpus import HERE,CATS,MASK,filehash,byte1,json,np,Path
import argparse

def strata(den,delta,cat):
    rng=np.random.default_rng(20261217)
    j=np.hstack([rng.choice(ix,(20000,len(ix))) for k in CATS for ix in (np.flatnonzero(cat==k),)])
    means=delta.sum(1)/den.sum()
    doc=delta.mean(0)
    ci_doc=(doc[j].sum(1)/den[j].sum(1))
    # Use a single common seed sample across the documents in each draw.
    ids=rng.integers(0,len(delta),size=(len(j),len(delta)))
    joint=delta[ids[:,:,None],j[:,None,:]].mean(1).sum(1)/den[j].sum(1)
    loo=(doc.sum()-doc)/(den.sum()-den)
    return dict(delta=float(means.mean()),per_seed=means.tolist(),
                ci_docs=np.quantile(ci_doc,[.025,.975]).tolist(),
                ci_joint=np.quantile(joint,[.025,.975]).tolist(),wins=int((doc<0).sum()),
                per_doc=(doc/den).tolist(),drop_one_range=[float(loo.min()),float(loo.max())])
def paired_seeds(y,r,x,base,cat):
    assert y.shape==r.shape and x.dtype==bool and y.shape[1]==len(x)==base[-1]
    a=y[:,x].mean(1)
    b=r[:,x].mean(1)
    result=dict(n=int(x.sum()),trial=float(a.mean()),reference=float(b.mean()),
                trial_seeds=a.tolist(),reference_seeds=b.tolist())
    den=np.add.reduceat(x.astype(np.int64),base[:-1])
    diff=np.add.reduceat(np.where(x[None,:],y-r,0.),base[:-1],axis=1)
    if (den>0).all():
        result.update(strata(den,diff,cat))
        chk=resample((y-r).mean(0),x,base,cat)
        assert abs(result['trial']-result['reference']-result['delta'])<1e-8
        np.testing.assert_allclose(result['ci_docs'],chk['ci'],atol=1e-9)
    else:
        result['delta']=float((a-b).mean())
    return result
def summary(y,r,yp,rp,m,cat,adaptive=None):
    n=len(m['seen'])
    u=~m['seen']
    b=m['base']
    assert u.dtype==m['no17'].dtype==bool and n==b[-1]
    masks=dict(all=np.ones(n,bool),unseen=u,strict=u&m['no17'],seen=~u,no17=m['no17'])
    labels=np.repeat(cat,np.diff(b))
    masks.update({key:u&(labels==key) for key in CATS})
    assert sum(masks[key].sum() for key in CATS)==u.sum()
    pairs=[('raw',y,r),('post',yp,r),('both',yp,rp),('plain_vs_post',y,rp),
           ('candidate_gain',yp,y),('reference_gain',rp,r)]
    if adaptive is not None:
        ya,ra=adaptive
        pairs.extend([('adaptive',ya,r),('both_adapt',ya,ra),('raw_vs_adapt',y,ra),
                      ('extra_candidate_gain',ya,yp),('extra_reference_gain',ra,rp)])
    out={}
    for tag,p,q in pairs:
        out[tag]={k:paired_seeds(p,q,x,b,cat) for k,x in masks.items()}
    return out
def check_speed(p,study):
    data=json.loads(p.read_text())
    meta=data.get('meta',data)
    assert meta['weights']==study['sha'] and not meta['pilot']
    rows=data['runs']
    assert sorted((v['prefix'],v['category']) for v in rows)==sorted((x,c) for x in [256,1024,2592] for c in CATS)
    samples=[];least=1e10;maxerror=0.;mis=0
    for v in rows:
        count=30 if v['prefix']==2592 else 7
        assert (v['warm'],v['reps'])==((5,30) if count==30 else (2,7))
        assert v['doc_id']==v['category']+'-val-0000'
        a,b=map(np.array,v['ns'])
        assert len(a)==len(b)==count and np.min(a)>0 and np.min(b)>0
        ratio=float(np.exp(np.log(a/b).mean()))
        assert abs(ratio-v['speed'][0])<1e-8
        least=min(least,ratio)
        samples.extend(a/b)
        for col in v['verify']:
            maxerror=max(maxerror,col.get('max_error',col.get('logp_error',float('inf'))))
            mis+=len(col.get('mismatch',col.get('mismatches',[])))
    q=np.array(samples)
    assert len(q)==132 and np.isclose(least,data['min_avg']) and data['n_under']==(q<6).sum()
    return dict(min_avg=least,max_avg=max(r['speed'][0] for r in rows),n_under=int((q<6).sum()),
                minimum=float(q.min()),max_log_error=maxerror,argmax_disagreements=mis,
                mean_speed=float(np.exp(np.log(q).mean())),n=len(q),hash=filehash(p))
def gather(runs,fresh=False):
    rows=[];seeds=[];provenance=[];adapt=[]
    if fresh:
        docs=json.loads((HERE/'independent/sources.json').read_text())
        m=dict(np.load(HERE/'independent/masks.npz'))
        cat=np.array([z['category'] for z in docs]);assert len(cat)==18
    else:
        m=dict(np.load(MASK));cat=m['category'];assert len(cat)==13
    configs=[]
    for run in runs:
        cfg=json.loads((run/'run.json').read_text())
        configs.append(cfg)
        done=json.loads((run/'complete.json').read_text())
        assert cfg['id']==done['id'] and done['sha']==filehash(run/'weights.safetensors')
        v=cfg['seed'];seeds.append(v)
        assert cfg['params']<=30000000 and done['bytes']==cfg['batch']*cfg['length']*cfg['steps']<=300000000
        if fresh or (run/'paired.json').exists():
            j=HERE/'independent'/(run.name+'.json') if fresh else run/'paired.json'
            test=json.loads(j.read_text())
            assert test['reference_seed']==v
            assert test['source_split']==(filehash(HERE/'independent/sources.json') if fresh else cfg['manifest'])
            assert test['split']==('fresh' if fresh else 'val')
            assert test['post'] and test['history']==filehash(HERE/'history.hpp')
            arr=np.load(j.with_suffix('.npz'))
            trial,ref,yp,rp=[arr[k].astype(float) for k in ['y','ref','post','ref_post']]
            if test['adaptive']:
                assert test['adapt_history']==filehash(HERE/'adaptive.hpp')
                adapt.append([arr[k].astype(float) for k in ['adapt','ref_adapt']])
            if not fresh:
                assert test['windows']==358 and np.max(np.abs(ref-byte1(v)[0]))<.003
                assert np.max(np.abs(rp-np.load(HERE/'baseline'/f's{v}.npz')['post']))<.003
            for group,a in (('results',trial),('both',yp)):
                assert abs(a[~m['seen']].mean()-test[group]['unseen']['bpb'])<1e-6
        else:
            j=run/'val.json'
            test=json.loads(j.read_text())
            assert test['split']=='val' and test['seed']==v and test['windows']==358
            a=np.load(j.with_suffix('.npz'))
            q=HERE/'baseline'/('s'+str(v)+'.json')
            report0=json.loads(q.read_text())
            assert report0['seed']==v and report0['history']==filehash(HERE/'history.hpp')
            ra=np.load(q.with_suffix('.npz'))
            ref=byte1(v)[0]
            assert np.max(np.abs(ra['bits']-ref))<.003
            trial,yp,rp=[z.astype(float) for z in (a['bits'],a['post'],ra['post'])]
            for k,arr in [('unseen',~m['seen']),('strict',~m['seen']&m['no17'])]:
                assert abs(test['result'][k]['bpb']-trial[arr].mean())<1e-6
                assert abs(test['result']['post'][k]['bpb']-yp[arr].mean())<1e-6
        assert test['weights']==done['sha'] and test['id']==cfg['id']
        rows.append((trial,ref,yp,rp))
        provenance.append(dict(seed=v,weights=done['sha'],bytes=done['bytes'],elapsed=done['elapsed'],
                               hashes=[filehash(j),filehash(j.with_suffix('.npz'))]))
    assert len(set(seeds))==len(seeds)
    for key in ('params','shape','network','batch','length','lr','warm','flat','steps','data_seed','manifest','dev','code'):
        assert all(a[key]==configs[0][key] for a in configs)
    y,r,yp,rp=map(np.stack,zip(*rows))
    assert np.isfinite([y,r,yp,rp]).all()
    assert len(adapt) in (0,len(rows))
    if adapt:assert np.isfinite(adapt).all()
    s=summary(y,r,yp,rp,m,cat,tuple(map(np.stack,zip(*adapt))) if adapt else None)
    out={'seeds':seeds,'study':provenance,'network':cfg['network'],'parameters':cfg['params'],
         'split':'fresh' if fresh else 'val','scores':s,'script':filehash(__file__)}
    if not fresh and 7 in seeds:
        main=runs[seeds.index(7)]
        done=json.loads((main/'complete.json').read_text())
        out['speed']={}
        for tag,p in [('raw','bench.json'),('post','mixed.json'),('both','both.json'),
                      ('adaptive','adaptive_speed.json'),('both_adapt','both_adapt_speed.json')]:
            if (main/p).exists():
                bench=json.loads((main/p).read_text())
                assert bench.get('adaptive',False)==(tag in ('adaptive','both_adapt'))
                assert bench.get('mixed',False)==(tag in ('both','both_adapt'))
                out['speed'][tag]=check_speed(main/p,done)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--fresh',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert not a.output.exists()
    result=gather(a.runs,a.fresh)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,v in result['scores'].items():
        b=v['unseen']
        print(k,round(b['trial'],6),round(b['reference'],6),round(b['delta'],6),np.round(b['ci_docs'],6),
              'strict',round(v['strict']['delta'],6),'wins',b['wins'])
    if 'speed' in result:print(result['speed'])
