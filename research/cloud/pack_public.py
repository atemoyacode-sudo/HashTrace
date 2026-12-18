"""Build the private Kaggle input exclusively from verified public corpus sources.
No training script, credential, computer path, existing run result or official validation document is packed.
"""
import sys,tarfile,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from corpus import json,np,ROOT,HERE,DATA,data_splits,read,small_dev,filehash,sha
import pyarrow.parquet as pq
def verify(docs):
    manifest=json.loads((DATA/'manifest.json').read_bytes())
    info=manifest['inputs']
    txt=(ROOT/'raw_v3/enwik8/enwik8').read_bytes()
    assert sha(txt)==info['enwik8_sha256']
    parq=ROOT/'raw_v3/jawiki'/info['jawiki_parquet']
    assert filehash(parq)==info['jawiki_parquet_sha256']
    py=Path(sys.base_prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'
    ids={x['id']:x['sha256'] for d in docs if d['category']=='ja' for x in d['sources']}
    verified=set()
    for chunk in pq.ParquetFile(parq).iter_batches(batch_size=4096,columns=['id','title','text']):
        for r in chunk.to_pylist():
            if r['id'] not in ids:continue
            assert sha((r['title']+'\n\n'+r['text']).encode('utf-8'))==ids[r['id']]
            verified.add(r['id'])
    assert verified==set(ids)
    counts={'en':0,'code':0,'ja':0}
    for d in docs:
        assert d['split']=='train'
        original=read(d);sent=[]
        for a in d['sources']:
            k=d['category'];counts[k]+=1
            if k=='code':
                assert a['source']=='python3.13 stdlib'
                dest=(py/a['path']).resolve()
                assert dest.is_relative_to(py.resolve()) and dest.suffix=='.py' and 'site-packages' not in dest.parts
                b=dest.read_bytes()
            elif k=='en':
                assert a['source']=='enwik8'
                b=txt[a['offset']:a['offset']+a['length']]
            elif k=='ja':
                assert a['source']==info['jawiki_parquet'] and a['id'] in verified and a['sha256']==ids[a['id']]
                b=original[a['doc_offset']:a['doc_offset']+a['bytes']]
            else:raise ValueError(k)
            assert sha(b)==a['sha256']
            sent.append(b)
        sep=b'' if d['category']=='en' else b'\n\n'
        assert sep.join(sent)+sep==original
    print('verified source items',counts,flush=True)
    return manifest['licences']

def pack():
    root=HERE/'cloud'/'ds'
    tr,dev,val=data_splits()
    assert len(tr)==2658 and len(dev)==15
    licenses=verify(tr+dev)
    train=b''.join(read(a) for a in tr)
    small=small_dev(dev,1536,32).tobytes()
    meta={'source':filehash(DATA/'manifest.json'),'licenses':licenses,'train_lengths':[a['bytes'] for a in tr],
          'train_sha':sha(train),'small_sha':sha(small),'dev':[a['doc_id'] for a in dev],
          'source_urls':['https://www.mattmahoney.net/dc/textdata.html','https://huggingface.co/datasets/wikimedia/wikipedia','https://github.com/python/cpython/tree/v3.13.9/Lib']}
    assert len(train)==209035696 and len(small)==147456
    items={'docs.bin':train,'monitor.bin':small,'corpus.json':json.dumps(meta,sort_keys=True).encode('utf8')}
    dest=root/'code.bin'
    assert not dest.exists()
    with tarfile.open(dest,'w:gz',compresslevel=2) as tar:
        for name,raw in items.items():
            entry=tarfile.TarInfo(name)
            entry.size=len(raw);tar.addfile(entry,io.BytesIO(raw))
    with tarfile.open(dest,'r:gz') as tar:
        assert tar.getnames()==list(items)
        for k,b in items.items():assert tar.extractfile(k).read()==b
    slug='byte-public-corpus-dec17'
    info=dict(id='KAGGLE_USER/'+slug,title=slug,licenses=[{'name':'other'}])
    (root/'dataset-metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    print('local data signature',meta['source'],meta['train_sha'],meta['small_sha'],filehash(dest))
    print(dest.name,dest.stat().st_size,{'train':len(train),'dev_short':len(small),'official_eval':0})
if __name__=='__main__':pack()
