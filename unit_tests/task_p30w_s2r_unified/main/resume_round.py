from pathlib import Path
import json,traceback
from s2r_unified.resume_check import collect,expand,save,ProcessPoolExecutor,run
base=run.HOME/'恢复'
dest=base/'复审'
def worker(job):
    s,k=job
    try:
        data=collect((base,s,k))
        with (dest/(s+'_'+k+'.json')).open('x') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False)
        return True
    except Exception:
        traceback.print_exc()
        print(s,k,'FAILED',flush=True)
        return False
if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    jobs=[(s,k) for s,k in expand.ALL if (base/'日志'/(s+'_'+k+'.log.rc')).exists() and not (dest/(s+'_'+k+'.json')).exists()]
    with ProcessPoolExecutor(4) as pool: print('reviewed',len(jobs),sum(pool.map(worker,jobs)),flush=True)
    if len(list(dest.glob('*.json')))==len(expand.ALL):
        rows=[json.loads((dest/(s+'_'+k+'.json')).read_text()) for s,k in expand.ALL]
        folder=base/'巡检'
        folder.mkdir()
        for name,data in [('等帧',[r for r,c,v in rows]),('横穿',[c for r,c,v in rows]),('到站',[p for r,c,v in rows for p in v])]:
            save(folder,name,data)
            print(name,len(data),flush=True)
