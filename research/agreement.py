import sys
from decode import *
def main():
    data=np.load(sys.argv[2])
    c,w,cfg=load_run(sys.argv[1],'partial' in sys.argv)
    engine=Machine(c,w)
    y=data['raw']
    x=torch.from_numpy(y)
    outputs={'CPU':forward(y,c,w),'MLX32':torch.from_numpy(data['fp32']),'MLX16':torch.from_numpy(data['bf16'])}
    outputs['C++']=torch.from_numpy(np.stack([engine.start().run(row.tobytes(),True)[1] for row in y]))
    fp=Path(sys.argv[1])/'numeric.npz'
    if fp.exists():
        extra=np.load(fp)
        outputs['MLX_CPU']=torch.from_numpy(extra['cpu_fast'])
    base=outputs['CPU']
    for k,v in outputs.items():
        diff=(v.log_softmax(-1)-base.log_softmax(-1)).abs()
        report=dict(bpb=float(bits(v,x).mean()),logp_max=float(diff.max()),logp_mean=float(diff.mean()),top1=int((v.argmax(-1)!=base.argmax(-1)).sum()))
        print(k,report,flush=True)
        assert torch.isfinite(v).all()
        if k in ('CPU','C++','MLX_CPU'):assert float(diff.max())<.003
        if k in ('MLX32','MLX16'):assert abs(float(bits(v,x).mean()-bits(base,x).mean()))<.03
        if k=='MLX32' and fp.exists():print('GPU MLX32 strict check',float(diff.max())<.003)
if __name__=='__main__':main()
