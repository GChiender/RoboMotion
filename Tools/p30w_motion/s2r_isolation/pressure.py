"""Fourteen independent CPU scorers validating archived simulated missions."""
import multiprocessing as mp,sys,time,os,json
from pathlib import Path
from .factor import PREVIOUS,require,read
from s2r_interleave.grade import score
SITES=['V'+str(k) for k in range(701,715)]
def worker(args):
    i,s,ready,quit,result=args
    os.sched_setaffinity(0,[list(range(8))+list(range(12,18))][0][i:i+1])
    run=PREVIOUS/'实跑15'
    pinned=next(r for r in read(PREVIOUS/'评估15/执行.csv') if r['site']==s)
    start=time.monotonic_ns()
    count=0
    ready.put(s)
    while not quit.is_set() or not count:
        a,_,_=score((run,'overlap15',s,'pauseC'))
        require({k:str(v) if v is not None else '' for k,v in a.items()}==pinned,'physics changed')
        count+=1
    result.put(dict(site=s,start_ns=start,end_ns=time.monotonic_ns(),rounds=count,cpu_ns=time.process_time_ns()))
def main(path):
    ready=mp.Queue();result=mp.Queue();quit=mp.Event()
    jobs=[mp.Process(target=worker,args=((i,s,ready,quit,result),)) for i,s in enumerate(SITES)]
    for job in jobs:job.start()
    try:
        require(sorted(ready.get(timeout=90) for _ in jobs)==SITES,'startup')
        print('RUNNING',flush=True)
        sys.stdin.readline()
    finally:
        quit.set()
        for job in jobs:job.join()
    require(not any(job.exitcode for job in jobs),'child exit')
    data=sorted([result.get(timeout=4) for _ in jobs],key=lambda x:x['site'])
    with path.open('x') as f:json.dump(data,f,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
