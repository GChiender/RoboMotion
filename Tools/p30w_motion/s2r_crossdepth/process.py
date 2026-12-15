"""Independently verify immutable evidence as the simulation workers complete."""
import time,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from .scene import HERE,IDS,ARMS,sha,require,load
from . import clockfit,score,zone,scene

def signatures():
    return {p.name:sha(p) for p in (Path(module.__file__) for module in (clockfit,score,zone,scene))}

def one(site):
    d=score.evaluate(site)
    clocks=[];events=[]
    for arm in ARMS:
        r,f=clockfit.render(HERE,site,arm,timing)
        clocks.extend(r)
        events.extend(f)
    doc=dict(d,signature=signatures(),clocks=clocks,events=events)
    with (results/(site+'.json')).open('x') as f:print(json.dumps(doc,ensure_ascii=False,allow_nan=False),file=f)
    return site,len(events),sum(x['qualified_depth'] for x in d['checks'] if x['distance']==1.2)

def process(root,dest,jobs):
    global timing,results,HERE
    results=dest
    results.mkdir(exist_ok=True)
    timing=clockfit.table()
    score.HERE=HERE=root
    pending=list(IDS)
    running=set()
    with ProcessPoolExecutor(jobs) as pool:
        while pending or running:
            for s in pending.copy():
                if len(running)>=jobs:break
                p=[HERE/'日志'/f'{s}_{a}.log.rc' for a in ARMS]
                if not all(f.exists() and f.stat().st_size for f in p):continue
                require(all(f.read_text().strip()=='0' for f in p),s+' failed')
                running.add(pool.submit(one,s))
                pending.remove(s)
            if running:
                done,running=wait(running,timeout=4,return_when=FIRST_COMPLETED)
                for job in done:print(*job.result(),flush=True)
            elif pending:time.sleep(4)
if __name__=='__main__':process(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
