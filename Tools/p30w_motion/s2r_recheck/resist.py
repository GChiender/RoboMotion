"""Offline ablation of passive resistance at hips and wheel axles."""
import itertools,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from . import support as s
from .support import require,sha,write

BASE=(0.,0.,1.)
GRID=list(itertools.product((0.,.5,1.,1.5,2.,3.),(0.,.25,.5,.75,1.,1.5),(1.,.5)))
WHEEL=(3,.005,.7)


def force_rows(m):
    d=mj.MjData(m)
    d.qpos[2]=1.5
    d.qvel[6:]=.4
    mj.mj_forward(m,d)
    return d.efc_id[d.efc_type==mj.mjtConstraint.mjCNSTR_FRICTION_DOF]


def modify(bot,par,p):
    require(p in GRID,'grid')
    hip,wheel,gain=p
    result=s.modify(bot,WHEEL)
    m=result.model
    for i,n in enumerate(s.st.dyn.JOINTS):
        if i%4 not in (0,3):continue
        j=m.joint(n).dofadr[0]
        require(m.dof_frictionloss[j]==0,'unexpected loss')
        m.dof_frictionloss[j]=hip if i%4==0 else wheel
        if i%4==3:
            motor=m.actuator('motor_'+n)
            require(motor.gainprm[0]==1.,'unexpected wheel gain')
            motor.gainprm[0]=gain
    np.testing.assert_array_equal(sorted(force_rows(m)),np.flatnonzero(m.dof_frictionloss>0.))
    return result,par


def one(args):
    src,n,p,out,tag=args
    row=s.replay(src,n,p,out,tag,alter=modify)
    if out and p==BASE:
        with np.load(out/(n+'_'+tag+'.npz')) as z,np.load(out.parent/'轮地敏感性'/(n+'_width.npz')) as ref:
            for k in ref:np.testing.assert_array_equal(z[k],ref[k])
    return row


def run(src,out):
    ref=out.parent/'轮地敏感性/frozen.json'
    require(tuple(json.loads(ref.read_text())['width'])==WHEEL,'support')
    out.mkdir()
    write(out/'plan.json',dict(source=sha(src/'SHA256SUMS'),script=sha(Path(__file__)),upstream=sha(ref),
            columns=['hip_loss','wheel_loss','wheel_gain'],grid=GRID,train=s.TRAIN,check=s.TEST))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(one,[(src,n,p,None,'train') for p in GRID for n in s.TRAIN]))
        scores=[]
        for i,p in enumerate(GRID):
            rows=train[i*2:i*2+2]
            rank=s.rank(rows)
            if rank is not None:
                speed=float(np.mean([v['wheel_rad_s'] for r in rows for v in r['scores'].values()]))
                scores.append((rank,speed,p))
        full,half=(min(x for x in scores if x[2][2]==g)[-1] for g in (1.,.5))
        speed=min(scores,key=lambda x:x[1])[-1]
        print('full half speed',full,half,speed,flush=True)
        write(out/'frozen.json',dict(train=train,scores=scores,full=full,half=half,speed=speed))
        choices=[(BASE,'start'),(full,'full'),(half,'half'),(speed,'speed')]
        rows=list(pool.map(one,[(src,n,p,out,k) for n in s.TRAIN+s.TEST for p,k in choices]))
    for row in rows:
        if row['segment'] in s.TRAIN:require(dict(row,model='train') in train,'repeat')
    s.st.tables(out,rows)
    s.report(rows)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
