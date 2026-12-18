"""Compare the actual training code in full and mixed precision with FP32 inference."""
import sys, json
from pathlib import Path
from net import mx, forward
import numpy as np
from config import Design
from corpus import data_splits,read
from pilot import pack
def main():
    run=Path(sys.argv[1]);out=Path(sys.argv[2])
    assert not out.exists()
    cfg=json.loads((run/'run.json').read_text())
    c=Design.load(cfg['shape'])
    p=run/('weights.safetensors' if (run/'complete.json').exists() else 'resume.safetensors')
    ws,meta=mx.load(str(p),return_metadata=True)
    assert cfg['id']==meta['id']
    w={k:a for k,a in ws.items() if not k.startswith('opt.')}
    del ws
    assert sum(v.size for v in w.values())==c.count()
    dev=data_splits()[1]
    arrays=[np.frombuffer(read(dev[i])[:1536],dtype=np.uint8) for i in [1,6,11]]
    raw=np.stack(arrays)
    x,idx,y=pack(raw,c)
    result={}
    for key,ty in [('fp32',mx.float32),('bf16',mx.bfloat16)]:
        pred=forward(w,x,idx,c,ty)
        result[key]=np.asarray(pred)
    np.savez_compressed(out,raw=raw,**result)
    print('stored',meta)
if __name__=='__main__':main()
