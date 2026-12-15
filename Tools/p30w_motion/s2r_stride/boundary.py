"""Change only the request timestamp cutoff. No observed transitions enter the stepping code."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from .stride import phase,base,free,CHECK,HERE,MS,sha,load,write,require,table,simulate,seed_plan
from .compare import score,turns,entry
from .guard import edges
LAGS=(1400,1450,1455,1470,1480,1500,1600)

def job(data):
    root,a,p,future,lag=data
    phase.WORK=base.policy_clock.WORK=HERE
    with patch.object(base.old,'LAG',lag):
        z=simulate(a,p,future,1750,'plain',(0.,0.))
    if lag==1450:
        ref=HERE/'连续/D12_1750_00.npz'
        require(sha(ref)==load(ref.parent/'回执.json')['files'][ref.name],'changed reference')
        with np.load(ref) as orig:
            for k in z:np.testing.assert_array_equal(orig[k],z[k])
    path=root/f'G{lag}.npz'
    with path.open('xb') as fd:np.savez_compressed(fd,**z)
    return path.name,sha(path)

def run(root,n):
    root.mkdir()
    phase.WORK=base.policy_clock.WORK=HERE
    (k,raw,a,ev),=free.source(CHECK)
    p,future,s=seed_plan(k,raw,a,1750)
    with ProcessPoolExecutor(n) as pool:h=dict(pool.map(job,[(root,a,p,future,g) for g in LAGS]))
    ref=raw['raw_target_send_ns']
    sl=slice(*ref.searchsorted([a['t'][0]-1750*MS,a['t'][-1]]))
    actual=edges(ref[sl],raw['raw_target'][sl,3,4]==3)
    rows=[];marks=[]
    for lag in LAGS:
        name=f'G{lag}.npz'
        with np.load(root/name) as data:z=dict(data)
        sensor=z['frame']+1500000
        changes=edges(sensor,z['walk'])
        require(len(changes)==len(actual)==10,'modes')
        tag=dict(lag_us=lag)
        for j,(a0,a1) in enumerate(zip(actual,changes)):
            marks.append(dict(**tag,event=['entry',*ev][j//2],mode='walk' if j%2==0 else 'stand',
                  board_ns=a0,sim_ns=a1,error_ms=(a1-a0)/MS,matched=int(abs(a1-a0)<MS)))
        total,=[r for r in score.by_time(z,score.aligned(raw,z),tag)[0] if r['window']=='total']
        lead=entry(raw,z,175)
        errors=[]
        for at in ev.values():
            cut=at+np.array([0,400])*MS
            t=raw['raw_imu_send_ns']
            use=slice(t.searchsorted(at)-1,t.searchsorted(cut[-1])+1)
            real=turns.angles(t[use],raw['raw_imu'][use,6:10],cut)[0]
            sim=turns.angles(z['t'],z['x'][:,[4,5,6,3]],cut)[0]
            errors.append(abs(sim-real))
        rows.append(dict(**total,stop=np.mean(errors),entry_leg=lead['leg'],entry_wheel=lead['wheel'],
           entry_gyro=lead['gyro'],at_cut_wheel=lead['cut_wheel'],aligned=int((abs(actual-changes)<MS).sum()),
           source='时序/'+name,digest=h[name]))
    table(root,'切换',marks);table(root,'灵敏度',rows)
    write(root/'回执.json',dict(files=h,code=sha(Path(__file__)),plan=sha(HERE/'边界计划.md'),device=False))

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
