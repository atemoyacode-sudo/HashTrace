"""Probe GPU precision independently of training. No metric changes."""
from pathlib import Path
from pilot import mx,pack
from config import Design
from net import forward
import numpy as np,json,sys
from local import HERE
folder=Path(sys.argv[1])
d=np.load(folder/'probe.npz')
cfg=json.loads((folder/'run.json').read_text())
c=Design.load(cfg['shape'])
w={k:v for k,v in mx.load(str(folder/('weights.safetensors' if (folder/'complete.json').exists() else 'resume.safetensors'))).items() if not k.startswith('opt.')}
mx.eval(w)
raw=d['raw']
x,h,_=pack(raw,c)
base=d['fp32']
org=mx.fast.scaled_dot_product_attention
def manual(q,k,v,scale,mask):
    assert mask=='causal'
    n=q.shape[-2]
    a=mx.arange(n)
    t=mx.where(a[:,None]>=a[None,:],(q@k.swapaxes(-1,-2))*scale,-1.e7)
    return mx.softmax(t,axis=-1)@v
r={}
for backend,act in [('gpu','manual'),('cpu','fast'),('cpu','manual')]:
    mx.set_default_device(mx.gpu if backend=='gpu' else mx.cpu)
    mx.fast.scaled_dot_product_attention=org if act=='fast' else manual
    name=backend+'_'+act
    r[name]=np.asarray(forward(w,x,h,c,mx.float32))
    e=np.abs(r[name]-base)
    print(name,e.max(),e.mean(),flush=True)
mx.set_default_device(mx.gpu)
z=np.random.default_rng(0).standard_normal((3,1536,c.d)).astype('f')
m=w['m0qkv']
v=mx.array(z)
a=np.array(v@m.T)
expected=z@np.asarray(m).T
print('gemm',np.abs(a-expected).max(),np.abs(a-expected).mean())
u=np.array(mx.fast.rms_norm(v,None,1e-6))
print('rms',np.abs(u-z/(np.mean(z**2,axis=-1,keepdims=True)+1e-6)**.5).max())
np.savez_compressed(folder/'numeric.npz',**r)
