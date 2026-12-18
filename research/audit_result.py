"""Recalculate the registered gates from all measurements. No score-based exclusion of runs."""
from pathlib import Path
from combine import gather
from corpus import filehash,CATS,np,json,byte1,MASK,HERE
import argparse
from reference import load_run

def speed_stat(s):
    return dict(region_floor=s['min_avg'],single_min=s['minimum'],below_six=s['n_under'],
                all_observations_at_least_six=bool(s['n_under']==0),
                regions_pass=bool(s['min_avg']>=6 and s['n']==132),
                numerical_checks_pass=bool(s['max_log_error']<.002 and not s['argmax_disagreements']))
def row(s,v):
    u=s['unseen']
    strict=s['strict']
    a=speed_stat(v)
    return dict(unseen=u['trial'],byte1=u['reference'],delta=u['delta'],ci=u['ci_docs'],
                interval_below_zero=u['ci_docs'][1]<0,seed_wins=int(sum(d<0 for d in u['per_seed'])),
                strict=strict['trial'],strict_byte1=strict['reference'],strict_delta=strict['delta'],speed=a,
                pass_registered=bool(a['regions_pass'] and a['numerical_checks_pass'] and u['ci_docs'][1]<0),
                all_measurements_clear_six=bool(a['all_observations_at_least_six'] and u['ci_docs'][1]<0))
def live_check(root):
    p=root/'live.json'
    if not p.exists():return {}
    doc=json.loads(p.read_text())
    batch=json.loads((root/'paired.json').read_text())
    live=np.load(p.with_suffix('.npz'))
    paired=np.load(root/'paired.npz')
    assert doc['weights']==batch['weights'] and doc['id']==batch['id']
    assert doc['split']==batch['split']=='val' and doc['device']=='live'
    m=np.load(MASK)
    ans={}
    for a,b in [('bits','y'),('post','post'),('adapt','adapt')]:
        if a not in live or b not in paired:continue
        d=live[a].astype(float)-paired[b]
        assert len(d)==923058 and np.isfinite(d).all()
        u=d[~m['seen']]
        ans[a]={'max_abs_bits':float(np.abs(d).max()),'mean_abs_bits':float(np.abs(d).mean()),
                'mean_signed_bits':float(d.mean()),'unseen_difference':float(u.mean()),
                'num_abs_over_003':int((np.abs(d)>.003).sum())}
        assert abs(u.mean())<1e-5 and abs(d.mean())<1e-5
    assert 'bits' in ans
    return ans
def judge(paths,full=False):
    assert len(paths) in (1,3)
    val=gather(paths)
    assert val['seeds']==[7,17,27][:len(paths)]
    assert 0<val['parameters']<=30_000_000
    result={'model':val['network'],'n':val['parameters'],'code':filehash(__file__),
            'seeds':val['seeds'],'metrics':{},'implementation':live_check(paths[0])}
    for tag,v in val['speed'].items():
        item=row(val['scores'][tag],v)
        result['metrics'][tag]=item
        print(tag,'delta %.7f'%item['delta'],'CI',np.round(item['ci'],6),'speed min',round(v['min_avg'],3),
              'under',v['n_under'],'pass',item['pass_registered'])
    if full:
        assert result['implementation'] and 'raw' in result['metrics']
        test=gather(paths,True)
        assert all(a['weights']==b['weights'] for a,b in zip(val['study'],test['study']))
        result['fresh']={key:{k:score[k] for k in ('all','unseen','strict')}for key,score in test['scores'].items() if key in result['metrics']}
        for k,v in result['fresh'].items():
            print('fresh',k,round(v['unseen']['delta'],6),np.round(v['unseen']['ci_docs'],6))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=Path);p.add_argument('--full',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    d=judge(a.runs,a.full)
    a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
