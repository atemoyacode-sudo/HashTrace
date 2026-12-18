import os,signal,subprocess,sys,time,tempfile,json,hashlib
from pathlib import Path
t0=time.monotonic()
def elapsed():return time.monotonic()-t0
local=CONFIG['cpu']
root=Path(os.environ['TEST_ROOT']) if local else Path('/kaggle')
input_dir=root/'input'
out=root/'working'
out.mkdir(exist_ok=True,parents=True)
stopped=False
def halt(*args):
    global stopped
    stopped=True
signal.signal(signal.SIGTERM,halt)
def emit(**d):
    d['elapsed_s']=round(elapsed(),3)
    s=json.dumps(d,indent=2)
    print(s,flush=True)
    (out/'status.json').write_text(s+'\n')
def work():
    global stopped
    import torch
    devices=2 if local else torch.cuda.device_count()
    print('devices',devices,torch.__version__,torch.version.cuda,sys.version,flush=True)
    if not local:
        for i in range(devices):print(i,torch.cuda.get_device_name(i),flush=True)
    if devices<1:raise RuntimeError('No CUDA GPU assigned')
    data=list(input_dir.rglob('code.bin'))
    assert len(data)==1
    pending=list(CONFIG['jobs']);running={};finished=[]
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        for k,v in SOURCES.items():(temp/k).write_text(v)
        while pending or running:
            for idx in list(running):
                p,log,task=running[idx]
                code=p.poll()
                if code is not None:
                    log.close()
                    name=task['name']
                    complete=(out/name/('pilot.json' if CONFIG['pilot'] else 'complete.json')).is_file()
                    finished.append(dict(name=name,exit=code,ok=code==0 and complete))
                    print('finished',name,code,round(elapsed(),2),flush=True)
                    del running[idx]
            if elapsed()>CONFIG['limit']:stopped=True
            if stopped:
                for p,log,task in running.values():p.terminate()
                deadline=time.monotonic()+75
                for p,log,task in running.values():
                    try:p.wait(timeout=max(1,deadline-time.monotonic()))
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    log.close()
                    finished.append(dict(name=task['name'],exit=p.returncode,ok=False,partial=True))
                break
            for idx in range(devices):
                if idx in running or not pending:continue
                task=pending.pop(0).copy()
                name=task['name']
                task.update(data=str(data[0]),dest=str(out/name),pilot=CONFIG['pilot'])
                if CONFIG['resume']:
                    srcs=[p.parent for p in input_dir.rglob('resume.safetensors') if p.parent.name==name]
                    assert len(srcs)==1
                    task['resume']=str(srcs[0])
                log=(out/(name+'.log')).open('w')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idx),PYTHONDONTWRITEBYTECODE='1',
                         OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
                command='audit.py' if 'audit.py' in SOURCES else 'learn.py'
                p=subprocess.Popen([sys.executable,'-u',command,json.dumps(task)],cwd=temp,env=env,
                    stdout=log,stderr=subprocess.STDOUT)
                print('start',name,'slot',idx,'seconds',round(elapsed(),2),flush=True)
                running[idx]=p,log,task
            if running:time.sleep(.5 if local else 2)
    for item in finished:
        log=(out/(item['name']+'.log')).read_text().splitlines()
        print(item['name'],*log[:3],*log[-8:],sep='\n',flush=True)
    ok=all(t['ok'] for t in finished) and len(finished)==len(CONFIG['jobs'])
    code=0 if stopped or ok else 1
    (out/'results.json').write_text(json.dumps(dict(devices=devices,pilot=CONFIG['pilot'],jobs=finished,ok=ok,
                    seconds=elapsed()),indent=2)+'\n')
    emit(exit_code=code,deadline_hit=stopped,jobs=finished)
    return code
try:ret=work()
except Exception:
    emit(exit_code=2,deadline_hit=False)
    raise
sys.exit(ret)
