"""Experimental shapes for run.py, pinned separately from all existing checkpoints.
The construction is fully represented by the Design fields stored in each run.json.
Use e.g. python3 -B variants.py train flat4x trials/flat4x --steps 2000.
"""
from dataclasses import replace
import sys,json
from pathlib import Path
from config import design,asdict
from corpus import filehash

def variant(name):
    for model in ['flat','three','four']:
        if name==model+'4x':
            return replace(design(model),rows=131072,sub=24)
        if name==model+'plain':
            return replace(design(model),orders=())
        if name==model+'2x':
            return replace(design(model),rows=65536,sub=48)
    if name=='flat256':
        return replace(design('flat'),d=256,n=6,f=640,distant=(2,4),rows=131072,sub=32)
    if name=='flat12':
        return replace(design('flat'),n=12,f=384,distant=(3,9),rows=131072,sub=32)
    if name=='flatmax':
        return replace(design('flat'),rows=131072,sub=32)
    if name=='threemax':
        return replace(design('three'),rows=131072,sub=28)
    if name=='three6':
        return replace(design('three'),gn=6,n=6,f=512,distant=(2,4),far=(1,4),
                       orders=(2,3,4,5,6),rows=131072,sub=32)
    raise KeyError(name)
def main():
    if len(sys.argv)<2:
        for key in ('flat4x','three4x','four4x','flatplain','threeplain','fourplain',
                    'flat256','flat12','flatmax','threemax','three6'):
            c=variant(key);assert c.count()<=30000000
            print(key,c.count())
        return
    mode=sys.argv.pop(1)
    key=sys.argv[1]
    shape=variant(key)
    assert shape.count()<=30_000_000
    if mode=='train':
        import run
        root=Path(sys.argv[2])
        root.mkdir(parents=True,exist_ok=True)
        record=root/'variant.json'
        data=json.dumps({'source':filehash(__file__),'shape':asdict(shape),'name':key},sort_keys=True,indent=2)+'\n'
        if record.is_file():assert record.read_text()==data
        else:record.write_text(data)
        run.design=variant
        import signal
        for sig in [signal.SIGINT,signal.SIGTERM,signal.SIGHUP]:
            signal.signal(sig,run.halt)
        run.run()
    elif mode=='pilot':
        import pilot
        pilot.design=variant
        pilot.main()
    else:raise ValueError('train or pilot')
if __name__=='__main__':main()
