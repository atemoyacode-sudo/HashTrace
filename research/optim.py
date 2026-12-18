"""Small, stateless MLX optimizer implementation. FP32 master weights and moments."""
import math
import mlx.core as mx

def group(key,w):
    if key in ('emb','head','grams'):return key
    if w.ndim<2:return 'vector'
    return 'muon'
def init_opt(w):
    r={}
    for key,v in w.items():
        r[key]=mx.zeros_like(v)
        if group(key,v)!='muon':r['v_'+key]=mx.zeros_like(v)
    return r
def polar(g,n=5):
    # Muon quintic Newton-Schulz iteration (Keller Jordan).
    flip=g.shape[0]>g.shape[1]
    z=g.T if flip else g
    z=(z*mx.rsqrt(mx.sum(z*z)+1e-14)).astype(mx.bfloat16)
    for _ in range(n):
        a=z@z.T
        b=mx.addmm(a,a,a,beta=-4.775,alpha=2.0315)
        z=mx.addmm(z,b,z,beta=3.4445)
    return (z.T if flip else z).astype(mx.float32)
def step(w,g,o,hyp):
    sc,lr,mu,correction1,correction2=[hyp[i] for i in range(5)]
    wp={};op={}
    rates={'emb':.023,'grams':.004,'head':.004,'vector':.006}
    for key,x in w.items():
        typ=group(key,x)
        grad=g[key].astype(mx.float32)
        if typ=='muon':
            v=op[key]=o[key]*mu+grad*(1.-mu)
            z=polar(grad*(1.-mu)+v*mu)
            scale=lr*max(1.,math.sqrt(x.shape[0]/x.shape[1]))
            wp[key]=x*(1.-.035*lr)-scale*z
        else:
            v=op[key]=o[key]*.9+grad*.1
            r=op['v_'+key]=o['v_'+key]*.97+grad*grad*.03
            update=(v*correction1)/(mx.sqrt(r*correction2)+1e-8)
            rate=sc*rates[typ]
            wp[key]=x*(1.-rate*(0. if typ=='vector' else .025))-rate*update
    return wp,op
def schedule(t,total,peak=.019,warm=180,flat=.38):
    # t starts at 1
    sc=min(1.,t/warm)*(.075+.925*(1.-max(0.,(t/total-flat)/(1.-flat))))
    mu=.85+.10*min(1.,t/400.)
    return mx.array([sc,sc*peak,mu,1/(1-.9**t),1/(1-.97**t)])
