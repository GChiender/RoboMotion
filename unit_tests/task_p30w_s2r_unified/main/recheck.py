"""Independent pass over completed raw jobs. Preserve failures and aggregate in plan order."""
import json,sys,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_unified.long_check import verify,combine,run,JOBS
home=run.HOME
dest=home/'复审'
def do(job):
    s,k=job
    try:
        record=verify((home,s,k))
        with (dest/(s+'_'+k+'.json')).open('x') as f:json.dump(record,f,ensure_ascii=False,allow_nan=False)
        return True
    except Exception:
        traceback.print_exc()
        print('FAIL',s,k,flush=True)
        return False
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    need=[(s,k) for s,k in JOBS if (home/'日志'/(s+'_'+k+'.log.rc')).exists() and not (dest/(s+'_'+k+'.json')).exists()]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        print('score',len(need),sum(pool.map(do,need)),flush=True)
    if len(list(dest.glob('*.json')))==len(JOBS):
        records=[json.loads((dest/(s+'_'+k+'.json')).read_text()) for s,k in JOBS]
        combine(home/'巡检',records)
