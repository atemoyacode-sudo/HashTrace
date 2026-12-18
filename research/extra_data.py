"""Independent test from local same-domain sources. Store only the source manifest and overlap masks."""
from corpus import *
import subprocess,re,sys,tempfile,random
def mk_match(qpaths,tpaths):
    x=''.join('Q'+str(i)+'\n' for i in qpaths)+''.join('T'+str(i)+'\n' for i in tpaths)
    raw=subprocess.run([str(HERE/'match')],input=x.encode(),stdout=subprocess.PIPE,check=True).stdout
    return np.frombuffer(raw,np.uint8).astype(bool).reshape(2,-1)
def mask_for(docs,refs):
    with tempfile.TemporaryDirectory() as d:
        paths=[]
        for i,b in enumerate(docs):
            p=Path(d)/str(i);p.write_bytes(b);paths.append(p)
        return mk_match(paths,[DATA/a['file'] for a in refs])
def streams():
    txt=(ROOT/'raw_v3/enwik8/enwik8').read_bytes()
    info=json.loads((DATA/'manifest.json').read_text())['inputs']
    assert sha(txt)==info['enwik8_sha256']
    starts=[a.start() for a in re.finditer(rb'  <page>',txt,flags=0) if a.start()>=95000000]
    for i,j in zip(starts,starts[1:]):
        yield 'en',str(i),txt[i:j]
    del txt
    import pyarrow.parquet as pq
    p=ROOT/'raw_v3/jawiki'/info['jawiki_parquet']
    assert filehash(p)==info['jawiki_parquet_sha256']
    for chunk in pq.ParquetFile(p).iter_batches(batch_size=256,columns=['id','title','text']):
        for row in chunk.to_pylist():
            if int(sha(row['id'].encode()),16)%10==0:
                yield 'ja',row['id'],(row['title']+'\n\n'+row['text']).encode()
    std=Path(sys.base_prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'
    for p in sorted(std.rglob('*.py')):
        if 'site-packages' in p.parts:continue
        key=str(p.relative_to(std))
        if int(sha(key.encode()),16)%10==0:
            data=p.read_bytes()
            try:data.decode()
            except UnicodeDecodeError:continue
            yield 'code',key,data

def prepare():
    allrows=json.loads((DATA/'manifest.json').read_text())['docs']
    orig=[d for d in allrows if d['split']=='train']
    known={s['sha256'] for d in allrows for s in d['sources']}
    keys={(d['category'],str(s.get('offset',s.get('id',s.get('path'))))) for d in allrows for s in d['sources']}
    picks={k:[] for k in CATS}
    for k,i,b in streams():
        h=sha(b)
        if not 200<=len(b)<=16*1024 or h in known or (k,i) in keys:continue
        picks[k].append((i,h,b))
        known.add(h)
    outputs=[];manifest=[]
    for k in CATS:
        rng=random.Random(121703)
        v=picks[k]
        rng.shuffle(v)
        count=0
        for j,(i,h,b) in enumerate(v):
            count+=len(b)
            if count>=540000:break
        grid=v[:j+1]
        print(k,'candidates',len(grid),count,flush=True)
        prev=mask_for([a[2] for a in grid],allrows)[0]
        pos=0;items=[];cur=[];size=0;idx=0;near=0
        for i,h,b in grid:
            density=prev[pos:pos+len(b)].mean()
            pos+=len(b)
            if density>=.15:near+=1;continue
            cur.append(b);size+=len(b)
            items.append(dict(sha256=h,id=i,n=len(b)))
            if size>=32768:
                raw=(b'' if k=='en' else b'\n\n').join(cur)
                outputs.append(raw)
                manifest.append(dict(doc_id=f'{k}-fresh-{idx:02d}',category=k,sha256=sha(raw),bytes=len(raw),parts=items))
                items=[];cur=[];size=0;idx+=1
                if idx==6:break
        assert idx==6
        print(k,'near excluded',near,'docs',idx,flush=True)
    seen,yes=mask_for(outputs,orig)
    base=np.cumsum([0]+list(map(len,outputs)))
    no=~yes
    for a in base[:-1]:no[a:a+16]=False
    out=HERE/'independent'
    out.mkdir(exist_ok=False)
    (out/'sources.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    np.savez_compressed(out/'masks.npz',seen=seen,no17=no,base=base)
    print('n',base[-1],'seen',seen.sum(),'strict',(no&~seen).sum())
def load():
    saved=HERE/'independent'
    docs=json.loads((saved/'sources.json').read_text())
    need={s['sha256'] for d in docs for s in d['parts']}
    src={}
    for k,i,b in streams():
        h=sha(b)
        if h in need:src[h]=b
    raws=[]
    for d in docs:
        data=(b'' if d['category']=='en' else b'\n\n').join(src[s['sha256']] for s in d['parts'])
        assert sha(data)==d['sha256']
        raws.append(data)
    return docs,raws,dict(np.load(saved/'masks.npz'))
if __name__=='__main__':
    if sys.argv[1]=='build':prepare()
    else:
        tr,dev,v=data_splits()
        x=mask_for([read(d) for d in v],tr+dev)
        a=np.load(MASK)
        assert np.array_equal(x[0],a['seen'])
        no=~x[1]
        for i in a['base'][:-1]:no[i:i+16]=False
        assert np.array_equal(no,a['no17'])
        print('existing masks reproduced')
