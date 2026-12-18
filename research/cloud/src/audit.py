"""Replay a few steps and compare CUDA graph updates to eager, starting each from identical state."""
import learn as q
import torch,sys,json
from pathlib import Path

def compare(args):
    root=Path(args['dest'])
    root.mkdir(exist_ok=True,parents=True)
    cpu=args.get('cpu',False)
    dev='cpu' if cpu else 'cuda'
    dt=torch.float32 if cpu else (torch.float16 if torch.cuda.get_device_capability()[0]<8 else torch.bfloat16)
    c=q.Design.load(args['shape'])
    train,tiny,meta=q.unpack(args['data'])
    g=q.stream(train,1536,8)
    w=q.init(c,7,dev)
    o=q.new_opt(w)
    p=q.init(c,7,dev)
    u=q.new_opt(p)
    fast=q.Engine(w,o,c,8,dt,dev,not cpu)
    slow=q.Engine(p,u,c,8,dt,dev,False)
    errors=[]
    for i in range(1,9):
        x=next(g)
        with torch.no_grad():
            for k in p:p[k].copy_(w[k])
            for k in u:u[k].copy_(o[k])
        old={k:v.detach().clone() for k,v in w.items()}
        f=fast.step(x,i,24414)
        if not cpu:torch.cuda.synchronize()
        s=slow.step(x,i,24414)
        if not cpu:torch.cuda.synchronize()
        with torch.no_grad():
            def distance(d,e):return float(sum((d[k]-e[k]).square().sum()for k in d).sqrt().item())
            err=distance(w,p);step=distance(p,old)
            relative=err/max(1e-12,step)
            losses=abs(f-s)
            state=distance(o,u)/max(1e-12,float(sum(x.square().sum() for x in u.values()).sqrt()))
        errors.append(dict(t=i,f=f,s=s,loss_diff=losses,rel_update=relative,rel_state=state))
        print('replay',i,losses,relative,state,flush=True)
        assert losses<.015 and step>0 and relative<.1 and state<.1
    q.atomic(root/'replay.json',dict(key=args['key'],results=errors,backend=dev))
if __name__=='__main__':
    torch.set_num_threads(2)
    args=json.loads(sys.argv[1])
    if args.get('cpu'):compare(args)
    else:
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False
        with torch.cuda.stream(torch.cuda.Stream()):compare(args)
        torch.cuda.empty_cache()
    q.main(args)
