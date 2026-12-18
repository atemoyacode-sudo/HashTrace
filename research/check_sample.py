"""Black-box verification of standalone inference, including replays past a 3456-byte window."""
import sys
from pathlib import Path
from sample import Model
from reference import load_run,forward,bits,torch,np
from corpus import read,data_splits,windows
from history import correct
from adapt_test import process
@torch.inference_mode()
def check(path,partial=False):
    c,w,cfg=load_run(path,partial)
    model=Model(path,partial=partial)
    torch.set_num_threads(2)
    raw=read(data_splits()[1][0])[:6293]
    y=np.full(len(raw),np.nan)
    yp=y.copy();ya=y.copy()
    for i,l,r in windows(len(raw)):
        x=np.frombuffer(raw[i:r],np.uint8).copy()[None]
        p=forward(x,c,w)
        y[l:r]=bits(p,torch.from_numpy(x))[0,l-i:].numpy()
        yp[l:r]=correct(raw[i:r],p[0].numpy())[l-i:]
        ya[l:r]=process(raw[i:r],p[0].numpy())[l-i:,-1]
    for post,exp in [(0,y),(1,yp),(2,ya)]:
        session=model.session(post)
        vals=[]
        for j in range(0,len(raw),137):
            p=session.next()
            assert np.all(p>0) and abs(p.sum()-1)<.00001
            x=session.accept(raw[j:j+137],True)
            assert abs(x[0]+np.log2(float(p[raw[j]])))<1e-10
            vals.extend(x)
        direct=model.score(raw,post)
        np.testing.assert_array_equal(direct,vals)
        error=np.abs(direct-exp)
        print(cfg['network'],'calibrated',post,'BPB',direct.mean(),'max bit diff',error.max(),'mean',error.mean(),flush=True)
        assert error.max()<.003 and abs((direct-exp).mean())<1e-5
        def sample():
            a=model.session(post)
            a.accept(raw[:3448])
            return a.generate(40,.89,161)
        assert sample()==sample()
    print('all prefix and overlap tests passed')
if __name__=='__main__':check(Path(sys.argv[1]),'partial' in sys.argv)
