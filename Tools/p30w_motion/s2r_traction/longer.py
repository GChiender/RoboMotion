"""Cross-check the shared-delay hypothesis over full-length traces without state correction."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,json
import numpy as np
from .steer import sim,mit,transfer,tune,write,sha,require,grid


def autonomous(job):
    model=transfer.model
    def build(*args):
        bot,par=model(*args)
        for joint in grid.st.dyn.JOINTS:par[joint]['delay_ms']=5.5
        return bot,par
    with patch.object(transfer,'model',build):
        r=sim(job)
    r['tag']='shared'
    path=job[2]/r['file']
    with np.load(path) as f:require(np.all(f['delay_ticks']==11),'wrong delays')
    return r


def run(src,rawpath,prev,folder,prior,pol,frozen,out):
    inputs=(src,rawpath,prev,folder,prior)
    cases=['D1','D2','CL2','CL3','CR1','CR2']
    w,p=json.loads(frozen.read_text())['models']['contact']
    lag=json.loads((pol/'freeze.json').read_text())['guard_us']
    old=json.loads((src/'inputs.json').read_text())['data']
    legs=list(tune.BASE)
    legs[4]=5.5
    out.mkdir()
    write(out/'design.json',dict(leg=legs,wheel=w,ground=p,clock=sha(pol/'freeze.json'),
         inputs=sha(src/'inputs.json'),code=sha(Path(__file__)),frozen=sha(frozen),lag=lag))
    # 'contact' selects the contact path in the old reporting code and avoids SR9 trace assertions.
    jobs=[(inputs,src.parent,out,n,'contact',w,p,False,lag) for n in cases]
    with ProcessPoolExecutor(max_workers=7) as pool:
        results=list(pool.map(autonomous,jobs))
        write(out/'policy.json',results)
        for a in results:print(a['name'],a['pass_count'],a['yaw_rmse_deg'],a['worst_wheel_rmse'])
        replay=list(pool.map(mit,[(src,rawpath,prev,old,out,'shared',n,w,legs,p) for n in cases+['D1R','D2R']]))
    grid.csv_out(out/'连续积分.csv',[r[0] for r in replay])
    grid.csv_out(out/'前段对照.csv',[v for r in replay for v in r[1]])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
