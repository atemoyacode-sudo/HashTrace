from pathlib import Path
import json,sys
import numpy as np
def report(fp):
    data=json.loads(Path(fp).read_text())
    a=data['runs']
    assert a[0]['network']==a[-1]['network']=='Byte1'
    b=data['batch']
    def times(z):return np.array(z['seconds'][z['skip']:])
    base=np.concatenate([times(a[0]),times(a[-1])])
    bps=data['length']*b
    print(f'batch {b} {bps} B x {len(base)//2} updates (Byte1 twice)')
    print('Byte1',round(bps/base.mean()),'B/s',round(max(a[0]['peak'],a[-1]['peak'])/1e9,2),'GB')
    for z in a[1:-1]:
        v=times(z)
        speed=base.mean()/v.mean()
        r=np.random.default_rng(10452)
        ratio=r.choice(base,(5000,len(base))).mean(1)/r.choice(v,(5000,len(v))).mean(1)
        print(z['network'],round(bps/v.mean()),'B/s',round(z['peak']/1e9,2),'GB',round(speed,3),np.quantile(ratio,[.025,.975]).round(3))
    return data
if __name__=='__main__':
    for p in sys.argv[1:]:report(p)
