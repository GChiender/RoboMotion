"""Offline candidate comparison on previously inspected layouts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
from s2r_frontier import transfer as tx,age
from s2r_arrival import drift
from s2r_mission.branch import m

def run(job):
    o,r,k,dead,model,margin,site,dyn,th,turn=job
    with patch.object(age,'delayed',lambda lag,sync:drift.controller(k,dead,th,turn) if lag==100 and sync else None):
        item=tx.execute((o,r,model,margin,site,dyn))
    m.write(r/(site+'.json'),item)
    print(site,dyn,k,dead,item['item']['entry']['row']['reason'],flush=True)

def main(o,root,mode):
    maps,model,plan=tx.setup(o)
    root.mkdir()
    jobs=[]
    if mode=='pilot':
        trials=[(k,b,[(s,'sr9') for s in ('P04','P46','P69')]) for k in (32,64) for b in (0,2)]
    else:
        trials=json.loads(Path(mode).read_text())
    m.write(root/'plan.json',dict(spec=plan,code=m.sha(Path(drift.__file__)),trials=trials))
    for k,b,pairs,*timing in trials:
        th,turn=timing or (4.1,3)
        for site,dyn in pairs:
            r=root/(f'K{k}-{b}-{dyn}'+(f'-T{th}' if timing else ''))
            if not r.exists():tx.prepare(r,maps)
            jobs.append((o,r,k,b,model,plan['margin'],site,dyn,th,turn))
    with ProcessPoolExecutor(4 if mode=="pilot" else 2) as pool:list(pool.map(run,jobs))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
