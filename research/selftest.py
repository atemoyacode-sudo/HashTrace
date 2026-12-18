import torch
from decode import *
from corpus import data_splits,read
from config import design
def synth(c):
    torch.manual_seed(123)
    w={'emb':torch.randn(257,c.d),'head':torch.randn(257,c.d)*.04}
    if c.orders:
        w.update(grams=torch.randn(c.rows*len(c.orders),c.sub)*.1,mapping=torch.randn(c.d,c.sub*len(c.orders))*.05)
    def stack(z):
        d,f,n,_,_=c.sizes(z)
        for j in range(n):
            k=z+str(j)
            for suffix,shape in [('qkv',(3*d,d)),('o',(d,d)),('up',(f,d)),('dn',(d,f))]:
                w[k+suffix]=torch.randn(*shape)*(.075 if suffix in ['qkv','up'] else .017)
            w[k+'mix']=torch.tensor([1.,.03])
            w[k+'scale']=torch.ones(d//64)*1.7
    stack('m')
    if c.g:
        w.update(compress=torch.randn(c.g,c.d*c.stride)*.04,expand=torch.randn(c.d*c.stride,c.g)*.02)
        stack('g')
    return w
if __name__=='__main__':
    dev=data_splits()[1]
    for key in ['three','four','flat']:
        c=design(key);w=synth(c);m=Machine(c,w)
        print(key,c.count())
        seq=read(dev[1])
        for l in [97,197,513,1540,3456]:
            val=check(c,w,seq[:l],m)
            print(l,round(val['max_error'],7),val['diff'])
            assert val['max_error']<.002
        ctx=m.start()
        ctx.run(seq[:123])
        cp=ctx.clone()
        _,a=ctx.run(seq[123:151],True)
        _,b=cp.run(seq[123:151],True)
        assert np.array_equal(a,b)
    y=torch.arange(257)[None,:]
    f=F.one_hot(y,257).float()
    assert abs(bits(f*0,y).mean().item()-math.log2(257))<1e-5
    assert bits(f*25,y).max().item()<1e-5
    assert bits(-f*25,y).min().item()>30
    print('uniform, perfect and inverted OK')
