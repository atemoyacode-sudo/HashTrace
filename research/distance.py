"""Replace history with another document in the same category; score exactly the same suffix."""
from reference import *
from corpus import data_splits,get_numpy,CATS
from local import HERE,ROOT
import time,sys
@torch.inference_mode()
def main(run,dest,partial):
    c,w,config=load_run(run,partial)
    torch.set_num_threads(4)
    t,dev,v=data_splits()
    assert not dest.exists()
    start=time.monotonic()
    # 12 blocks per document, each score is a run of 96 bytes at the end.
    specs=[0,96,384,768,1344]
    assert 1536%c.stride==0
    score={str(h):[] for h in [1440,*specs]}
    for k in CATS:
        pack=[get_numpy(d) for d in dev if d['category']==k]
        nblocks=12
        q=np.stack([x[:nblocks*1536].reshape(nblocks,1536) for x in pack])
        for h in [1440,*specs]:
            values=[]
            for j in range(nblocks):
                a=q[:,j].copy()
                if h<1440:a[:,:1440-h]=np.roll(a[:,:1440-h],1,axis=0)
                assert np.array_equal(a[:,1440-h:],q[:,j,1440-h:])
                val=bits(forward(a,c,w)[:,1440:],torch.from_numpy(q[:,j,1440:]))
                values.append(val.mean(1).numpy())
            row=np.stack(values,1).mean(1)
            score[str(h)].extend(map(float,row))
            print(k,h,round(row.mean(),6),round(time.monotonic()-start,1),flush=True)
    info={'id':config['id'],'seed':config['seed'],'docs':config['dev'],'target_bytes':15*12*96,
        'past_kept':score,'delta':{k:float(np.mean(v)-np.mean(score['1440'])) for k,v in score.items()}}
    dest.write_text(json.dumps(info,indent=2)+'\n')
    print(info['delta'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'--partial' in sys.argv)
