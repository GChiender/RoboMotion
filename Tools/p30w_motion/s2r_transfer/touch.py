"""Late support contacts only. Original floor, wheels, trunk and actuator parameters stay frozen."""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import copy,itertools,sys,json
import numpy as np
from . import fit_sit as f
from .stand import write,sha,require,tables
GRID=list(itertools.product([.005,.015,.025,.035,.045,.055,.065],[1.,1.5,2.]))
BASE=(.005,1.)


def leg_only(bot,params):
    require(params in GRID,'range')
    m=copy.copy(bot.model)
    for name in ('FL','RL','FR','RR'):
        g=m.geom(name+'_thigh_1')
        require(np.array_equal(g.solref,BASE),'model drift')
        g.solref[:]=params
    return replace(bot,model=m)


def once(args):
    base,n,params,out=args
    start=json.loads((base/'sessions.json').read_text())['cases'][n]['end_ns']
    contacts={}
    step=f.mj.mj_step
    def notice(m,d):
        time=d.time
        step(m,d)
        for a,b in d.contact.geom:
            if a==0 and b not in contacts:contacts[b]=(m.geom(b).name,time)
    with patch.object(f,'BASE',BASE),patch.object(f,'change',leg_only),patch.object(f.mj,'mj_step',notice):
        row=f.execute(args)
    row['first_contact_ms']={k:(row['proof']['init_ns']-start)/1e6+t*1000 for k,t in contacts.values()}
    if out and params!=BASE:
        with np.load(out/(n+'_fit.npz')) as z,np.load(out/(n+'_baseline.npz')) as orig:
            for k,clock in [('sim_q','state_ns'),('sim_wheel','state_ns'),('sim_gyro','imu_ns'),('sim_quat','imu_ns')]:
                mask=z[clock]+z['anchor_ns']<start
                np.testing.assert_array_equal(z[k][mask],orig[k][mask])
    return row


def run(base,out):
    out.mkdir()
    write(out/'plan.json',dict(grid=GRID,train=f.TRAIN,check=f.TEST,columns=['thigh_solref_s','thigh_damping_ratio'],
        code=sha(Path(__file__)),simulator=sha(Path(f.__file__)),data=sha(base/'sessions.json')))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(once,[(base,n,p,None) for p in GRID for n in f.TRAIN]))
        ranks=[]
        for k,p in enumerate(GRID):
            rows=train[k*2:k*2+2]
            rank=f.rank([dict(depth_mm=r['depth_mm'],scores={'release':r['scores']['release']}) for r in rows])
            if rank is not None:ranks.append(dict(params=p,rank=rank))
        best=min(ranks,key=lambda r:r['rank'])['params']
        frozen=out/'frozen.json'
        write(frozen,dict(best=best,scores=ranks,first=train))
        values=[]
        for p in dict.fromkeys([BASE,best]):
            cases=list(pool.map(once,[(base,n,p,out) for n in f.TRAIN+f.TEST]))
            require(cases[:2]==train[GRID.index(p)*2:GRID.index(p)*2+2],'repeat')
            values.extend(cases)
    write(out/'scores.json',dict(selected_sha=sha(frozen),check=values))
    tables(out,[json.loads(p.read_text()) for p in sorted(out.glob('*.json'))
                if p.stem.endswith(('_fit','_baseline'))])
    print('best',best)
    for r in values:
        z=r['scores']['release']
        print(r['segment'], r['params'],z['passed'],z['passed_axes'],round(r['depth_mm'],2),
              [round(x,4) for x in (max(z['leg_rad']),max(z['wheel_rad_s']),max(z['gyro_rad_s']),z['gravity_rmse_deg'])])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
