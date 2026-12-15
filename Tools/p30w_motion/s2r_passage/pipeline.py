"""Concurrent post-processing of finished missions. Commit only after the batch is closed."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import time,sys,hashlib
from .audit import jobs,study,one,load,require,save,sha


def ready(root,k):
    site,name,arm=k
    return all((root/d/arm/(site+'-gate.json')).is_file() for d in [name,name.split('_')[0]+'_clear'])


def collect(root,out,n):
    cfg,model=study.design()
    require(load(root/'设计.json')==cfg,'mismatch')
    keys=cfg['jobs']
    todo=set(range(len(keys)))
    running={};results={};readback={};last=time.monotonic()
    with ProcessPoolExecutor(n) as pool:
        while todo or running:
            for i in sorted(todo):
                if len(running)>=n*2:break
                k=keys[i]
                if not ready(root,k):continue
                s,kind,arm=k
                p=root/kind/arm
                if time.time()-(p/(s+'-gate.json')).stat().st_mtime<.3:continue
                readback[i]=load(p/(s+'-run.json'))
                running[pool.submit(one,(root,cfg,model,k,readback[i]))]=i
                todo.remove(i)
            if running:
                complete,_=wait(running,return_when=FIRST_COMPLETED,timeout=4)
                for task in complete:
                    i=running.pop(task)
                    try:results[i]=task.result()
                    except Exception:
                        print('INVALID',*keys[i],flush=True)
                        raise
                    last=time.monotonic()
                    if len(results)%16==0:
                        print('CHECKED',len(results),*keys[i],flush=True)
            else:time.sleep(1)
            require(time.monotonic()-last<360,'incomplete production')
    for _ in range(90):
        if (root/'回执.json').exists():break
        time.sleep(1)
    require([readback[k] for k in range(len(keys))]==load(root/'回执.json') and load(root/'设计.json')==cfg,'batch changed')
    groups=[[r for part in g for r in part] for g in zip(*(results[i] for i in range(len(keys))),strict=True)]
    rows=groups[0]
    require(len(rows)==len(keys) and sum(v['episodes'] for v in rows)==len(groups[4]),'scope')
    require(all(sha(root.parent/r['source'])==r['trace'] for r in rows),'trace changed')
    out.mkdir()
    for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        save(out,name,rows)
        print(name,len(rows),flush=True)


if __name__=='__main__':collect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
