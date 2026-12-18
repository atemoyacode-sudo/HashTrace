"""End-to-end test on deterministic synthetic byte arrays. No holdout predictions."""
from pathlib import Path
import argparse,tempfile
from unittest.mock import patch
import json,hashlib
import numpy as np
import torch
from safetensors.torch import save_file
from config import design,asdict
from corpus import sha,filehash,CATS
from selftest import synth
import evaluate,independent_eval
from history import correct
from adapt_test import process
from package_model import build
from combine import summary
def test(root):
    rng=np.random.default_rng(17)
    seq=[rng.integers(0,256,(80+3*i if i else 3659),np.uint8).tobytes() for i in range(18)]
    docs=[dict(doc_id=f'fiction-{i}',sha256=sha(x),category=CATS[i%3],bytes=len(x))for i,x in enumerate(seq)]
    data={d['doc_id']:x for d,x in zip(docs,seq)}
    base=np.cumsum([0]+list(map(len,seq)))
    mask={'base':base,'seen':np.arange(base[-1])%18==0,'no17':np.arange(base[-1])%3!=0}
    c=design('small')
    w=synth(c)
    run=root/'fixture';run.mkdir()
    cfg=dict(id='test',shape=asdict(c),params=c.count(),seed=7,network='small')
    weight=run/'weights.safetensors'
    save_file(w,str(weight),metadata={'id':'test','step':'1'})
    (run/'run.json').write_text(json.dumps(cfg))
    (run/'complete.json').write_text(json.dumps(dict(id='test',sha=filehash(weight))))
    args=argparse.Namespace(run=run,dest=root/'fresh.json',official=False,post=True,adaptive=True,threads=2)
    with patch.object(independent_eval,'load',lambda:(docs,seq,mask)):
        independent_eval.compare(args)
    with patch.object(evaluate,'read',lambda d:data[d['doc_id']]),torch.inference_mode():
        v,y,yp,ya=evaluate.evaluate(c,w,cfg,docs,False,'live',correct,process)
    arrays=np.load(root/'fresh.npz')
    assert v['windows']==19
    for z,k in [(y,'y'),(yp,'post'),(ya,'adapt')]:
        assert np.max(np.abs(z-arrays[k]))<.003
    y,r,yp,rp,ya,ra=[arrays[k].astype(float)[None,:] for k in ['y','ref','post','ref_post','adapt','ref_adapt']]
    s=summary(y,r,yp,rp,mask,np.array([d['category'] for d in docs]),(ya,ra))
    doc=json.loads((root/'fresh.json').read_text())
    for name,k in [('results','raw'),('both','both'),('trial_post','post'),('adapt_both','both_adapt')]:
        for group in ['all','unseen','strict']:
            assert abs(doc[name][group]['delta']-s[k][group]['delta'])<1e-6
    print('batch, streaming, posterior, window restart, paired and aggregation checks passed')
    build(run,root/'sample-fixture')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:test(Path(tmp))
