"""Build a private script notebook with the two inspectable sources and a static job list."""
import sys,os,json,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from config import design,asdict
from variants import variant
from corpus import filehash
def job(name,cpu=False,steps=None,graph=True):
    key,number=name.split(':')
    c=design(key) if key in ('three','four','flat') else variant(key)
    assert 0<c.count()<=30000000 and int(number) in (7,17,27)
    tag=key+(number if number!='7' else '')
    config={'shape':asdict(c),'key':key,'name':tag,'seed':int(number),'cpu':cpu,'graph':graph}
    if steps:config['steps']=steps
    return config
def prepare(folder,names,pilot,limit,cpu=False,steps=None,graph=True,resume=None,audit=False):
    dest=ROOT/folder
    dest.mkdir(exist_ok=True)
    code={s:(ROOT/'src'/s).read_text() for s in ('learn.py','config.py')}
    if audit:
        assert pilot
        code['audit.py']=(ROOT/'src/audit.py').read_text()
    assert all('/Users/' not in t and '://'+'' not in t for t in code.values())
    jobs=[job(k,cpu,steps,graph) for k in names]
    assert len(set(j['name'] for j in jobs))==len(jobs)
    sess='byte-r17-'+folder
    metadata=dict(id='KAGGLE_USER/'+sess,title=sess,code_file='run.py',language='python',kernel_type='script',
        is_private='true',enable_gpu='true',enable_tpu='false',enable_internet='false',
        machine_shape='NvidiaTeslaT4',dataset_sources=['KAGGLE_USER/byte-public-corpus-dec17'],
        competition_sources=[],model_sources=[],kernel_sources=(['KAGGLE_USER/byte-r17-'+resume] if resume else []))
    spec=dict(jobs=jobs,limit=limit,pilot=pilot,cpu=cpu,resume=resume)
    main='SOURCES='+repr(code)+'\nCONFIG='+repr(spec)+'\n'+(ROOT/'src/worker.py').read_text()
    assert '/Users/' not in main
    compile(main,'kernel.py','exec')
    files={'run.py':main,'kernel-metadata.json':json.dumps(metadata,indent=2)+'\n'}
    for fn,v in files.items():
        p=dest/fn
        if p.exists():assert p.read_text()==v,'Use a fresh folder after a change'
        else:p.write_text(v)
    print(metadata['id'],[j['name'] for j in jobs],len(main),filehash(dest/'run.py'),flush=True)
    return dest
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('targets',nargs='+')
    parser.add_argument('--limit',type=int,required=True)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--no-graph',action='store_true')
    parser.add_argument('--steps',type=int)
    parser.add_argument('--resume')
    parser.add_argument('--audit',action='store_true')
    a=parser.parse_args()
    prepare(a.folder,a.targets,a.pilot,a.limit,a.local,a.steps,not a.no_graph,a.resume,a.audit)
