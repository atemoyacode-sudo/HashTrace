"""Validate the private notebook output against the local input and the submitted source.
Link the completed local artifacts into trials/ without copying the model or replacing prior jobs.
"""
import json,sys,ast,os,time,math,hashlib
from pathlib import Path
CLOUD=Path(__file__).resolve().parent
sys.path.insert(0,str(CLOUD.parent))
from config import Design
from corpus import DATA,HERE,sha,filehash,data_splits
from reference import load_run
import numpy as np

def verify(name,tag=None,link=False):
    tag=tag or name
    out=CLOUD/('out-'+tag)
    nb=CLOUD/name
    meta=json.loads((nb/'kernel-metadata.json').read_text())
    assert meta['is_private']=='true' and meta['enable_internet']=='false'
    src=(nb/'run.py').read_text()
    tree=ast.parse(src)
    scripts,spec=[ast.literal_eval(stmt.value) for stmt in tree.body[:2]]
    code={k:sha(scripts[k].encode()) for k in ('learn.py','config.py')}
    report=json.loads((out/'results.json').read_text())
    state=json.loads((out/'status.json').read_text())
    print(meta['id'],report['devices'],'GPU(s)',round(report['seconds'],2),'s',report['ok'])
    assert state['exit_code']==0 and not state['deadline_hit'] and report['ok']
    assert set(j['name']for j in report['jobs'] if j['ok'])==set(j['name']for j in spec['jobs'])
    assert report['pilot']==spec['pilot']
    items=[]
    for task in spec['jobs']:
        label=task['name']
        root=out/label
        c=Design.load(task['shape'])
        assert 0<c.count()<=30_000_000
        log=(out/(label+'.log')).read_text()
        assert 'causality, hashes, cross-entropy, visibility OK' in log
        assert '7afe92ceb52f5db52e2c2138e17c91285ddd20d17d6cffd0266feb646de221af' in log
        rec=dict(name=label,network=task['key'],params=c.count(),seed=task['seed'])
        if spec['pilot']:
            pilot=json.loads((root/'pilot.json').read_text())
            assert pilot['params']==c.count() and pilot['key']==task['key']
            b=next(v for v in pilot['trials'] if v['batch']==8)
            assert b['save_reload'] and np.isfinite(b['losses']).all()
            assert b['losses'][-1]<b['losses'][0] and b['peak']<pilot['capacity']*.85
            rec.update(projected_minutes=3e8/b['speed']/60,bps=b['speed'],peak=b['peak'])
            if 'audit.py' in scripts:
                audit=json.loads((root/'replay.json').read_text())
                assert audit['backend']=='cuda'
                scores=audit['results']
                assert [s['t'] for s in scores]==list(range(1,9))
                rec.update({k:max(s[k] for s in scores)for k in ('loss_diff','rel_update','rel_state')})
                assert rec['loss_diff']<.015 and rec['rel_update']<.1 and rec['rel_state']<.1
            print(label,round(rec['bps']),round(rec['projected_minutes'],2),round(rec['peak']/1e9,2),*[f'{rec[k]:.3g}' for k in ('loss_diff','rel_update','rel_state') if k in rec],flush=True)
        else:
            design,w,cfg=load_run(root)
            assert design==c and cfg['code']==code and cfg['network']==task['key']
            assert cfg['manifest']==filehash(DATA/'manifest.json') and cfg['data_seed']==1234
            assert cfg['seed']==task['seed'] and [cfg[k]for k in ('steps','length','batch')]==[24414,1536,8]
            assert cfg['dev']==[d['doc_id'] for d in data_splits()[1]]
            assert cfg['id']==sha(json.dumps({k:v for k,v in cfg.items() if k!='id'},sort_keys=True).encode())
            assert cfg['graph']==task['graph'] and cfg['lr']==.016
            done=json.loads((root/'complete.json').read_text())
            assert done['id']==cfg['id'] and done['step']==24414 and done['bytes']==299999232
            entries=[json.loads(line) for line in (root/'log.jsonl').read_text().splitlines()]
            steps=[int(z['step']) for z in entries]
            assert all(i<=j for i,j in zip(steps,steps[1:]))
            assert steps[-1]==24414 and set(range(0,24401,100)).issubset(steps)
            assert all(.05<row.get('bpb',1)<30 and .05<row.get('dev',1)<20 for row in entries)
            for k,v in entries[-1].items():assert done[k]==v
            rec.update(id=cfg['id'],weights=done['sha'],dev=done['dev'],elapsed=done['elapsed'],
                       bps=done['bytes']/done['elapsed'],peak=done['gpu_peak'])
            print(label,rec['id'][:10],round(rec['dev'],6),round(rec['elapsed']/60,2),'min',round(rec['bps']),'B/s',flush=True)
            del w
        items.append(rec)
    index={'source':filehash(nb/'run.py'),'id':meta['id'],'duration':report['seconds'],'actual':items}
    dest=CLOUD/(tag+'_validation.json')
    if dest.exists():assert json.loads(dest.read_text())==index
    else:dest.write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    if link and not spec['pilot']:
        for rec in items:
            label=rec['name']
            dest=HERE/'trials'/('cu_'+label)
            dest.mkdir(exist_ok=True)
            for f in ['complete.json','weights.safetensors','log.jsonl','run.json']:
                source=out/label/f;target=dest/f
                if target.exists():assert target.samefile(source)
                else:os.link(source,target)
    return index
if __name__=='__main__':verify(sys.argv[1],sys.argv[2] if len(sys.argv)>2 and sys.argv[2]!='--link' else None,'--link' in sys.argv)
