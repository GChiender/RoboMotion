"""Incremental offline checks. Only publish when all inputs are complete, matched and frozen."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,time
from . import clocks,grade
from .study import study,load,require,PIN

def check(root,out,n):
    spec=clocks.matrix()
    design=dict(parent=PIN,inputs=clocks.pins(),device=False,scenario=spec)
    require(load(root/'设计.json')==design,'inputs')
    model=study.model()
    tasks=[(g,i) for g,data in spec.items() for i in range(len(data['tasks']))]
    jobs={};seen={}
    end=time.monotonic()+2400
    with ProcessPoolExecutor(n) as pool:
        while len(jobs)<len(tasks) or not (root/'回执.json').exists():
            for job in jobs.values():
                if job.done():job.result()
            require(time.monotonic()<end,'timeout')
            for g,i in tasks:
                if (g,i) in jobs:continue
                meta=spec[g]
                task=meta['tasks'][i];s,k,a=task
                refs=[root/g/kind/a/(s+'-run.json') for kind in (k,'avoid_clear')]
                if not all(f.is_file() and time.time()-f.stat().st_mtime>=1 for f in refs):continue
                token=load(refs[0]);seen[g,i]=token
                jobs[g,i]=pool.submit(grade.one,(root/g,meta['cfg'],model,task,token,meta['mode'],meta['horizon'],g))
            time.sleep(2)
        checks=[jobs[k].result() for k in tasks]
    require(load(root/'回执.json')=={g:[seen[g,i] for i in range(len(data['tasks']))] for g,data in spec.items()},'jobs')
    require(load(root/'设计.json')==design and clocks.pins()==design['inputs'],'changed')
    grade.save_all(out,checks)

if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
