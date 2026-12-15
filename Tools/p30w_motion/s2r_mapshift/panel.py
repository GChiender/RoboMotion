"""Physical batch execution, no external agent transports."""
from .source import *
import sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from .dispatch import run
def batch(dest,maps,cases,n):
    dest.mkdir()
    start=time.monotonic()
    failures=[]
    with ProcessPoolExecutor(n) as pool:
        jobs={pool.submit(run,dest/(site+'_'+mode),site,mode,entry):(site,mode) for mode in cases for site,entry in maps.items()}
        for i,f in enumerate(as_completed(jobs),1):
            try:print(i,round(time.monotonic()-start,1),*f.result(),flush=True)
            except Exception:
                failures.append(jobs[f])
                __import__('traceback').print_exc()
    require(not failures,str(failures))
if __name__=='__main__':batch(Path(sys.argv[1]),load(sys.argv[3] if len(sys.argv)>3 else None),CASES,int(sys.argv[2]))
