"""Exact parameter and persistent KV shape counts plus idealized useful multiply-accumulates.
Includes the final state update. Does not model normalization, optimizer, hashing or vector ops.
"""
from config import design,Design
import json
LIMIT=3456
def weights(c):
    table=len(c.orders)*c.rows*c.sub
    lookups=len(c.orders)*c.sub
    embeddings=c.d*257
    unembed=embeddings
    projection=lookups*c.d
    expand=c.d*c.stride*c.g*2
    small=(4*c.d**2+2*c.d*c.f)*c.n
    large=(4*c.g**2+2*c.g*c.gf)*c.gn
    gains=(2+c.d//64)*c.n+(2+c.g//64)*c.gn
    values=dict(embedding=embeddings,head=unembed,input_table=table,mapping=projection,
              bridges=expand,small=small,large=large,scales=gains)
    assert sum(values.values())==c.count()
    matrix=(unembed+projection+small)+(large+expand)/c.stride
    return values,matrix
def kv(c):
    total=0
    for z in ('m','g'):
        d,_,n,_,_=c.sizes(z)
        for j in range(n):
            size,_=c.layout(z,j)
            total+=d*2*(size or (LIMIT//(c.stride if z=='g' else 1)+1))
    return total*4
def attention(c,p):
    # Consumed bytes p. The hidden state at p has p+1 positions including BOS.
    total=0
    for z in ('m','g'):
        d,_,n,_,_=c.sizes(z)
        if z=='g' and p%c.stride:continue
        pos=p if z=='m' else p//c.stride
        for j in range(n):
            size,off=c.layout(z,j)
            length=pos+1 if not size or pos<off else (pos-off)%size+1
            total+=2*d*length
    return total
def budget(c=None):
    if c:
        parts,dense=weights(c)
        params=c.count();cache=kv(c)
        attend=lambda p:attention(c,p)
    else:
        params=30295568
        parts={'block_matrix':(4*512**2+3*512*1280)*10,'head':257*512,'input':512*8,
               'embedding':258*8,'norm_bos':22*512}
        assert sum(parts.values())==params
        dense=parts['block_matrix']+parts['head']+parts['input']
        # decoder.py preallocates 4096 slots per head and folds in_proj into its input table.
        cache=512*10*4096*2*4
        attend=lambda p:2*512*10*(p+1)
    def window(a,b):
        assert not c or (b-a)%c.stride==0
        return dense+sum(attend(p) for p in range(a,b))/(b-a)
    return dict(params=params,parts=parts,weights_bytes=params*4,kv_bytes=cache,
                kv_min_for_limit=cache if c else 512*10*(LIMIT+1)*2*4,matrix_mac=dense,
                mean_mac_train1536=window(0,1536),mean_mac_3456=window(0,3456),
                middle_mac=window(1704,1752),short_mac=window(256,520),long_mac=window(2592,2856))
if __name__=='__main__':
    v={k:budget(design(k) if k!='Byte1' else None) for k in ('Byte1','three','four','flat')}
    print(json.dumps(v,indent=2))
