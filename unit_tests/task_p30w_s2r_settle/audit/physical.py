from pathlib import Path
import sys,numpy as np
import mujoco as mj
from s2r_settle import roll
from s2r_contact import policy_clock
from s2r_clock import engine
from s2r_initial import autonomous
from s2r.native import record
*inputs,p=map(Path,sys.argv[1:])
autonomous.WORK=engine.SCRATCH=policy_clock.WORK=Path(__file__).resolve().parent
for name,kind,mm,init in [('CL3','fit1',6,'prior'),('CR1','fit1',1,'warm'),('CL2','fit1',3,'prior'),('D2','fit1',0,'prior'),('CL3','sr9',6,'prior')]:
    raw,b,_,_,clock=roll.a.setup(tuple(inputs),name,0,0)
    with np.load(p/'滚动对照'/f'{name}_{kind}_r{mm}_{init}.npz') as f:z=dict(f)
    t=z['board'];rel=z['ticks']-t[0]
    r,idx=roll.create(roll.p.policy_closed.bare(raw),t,b['lag'],clock[0],None,kind=kind,mm=mm)
    if init=='prior':roll.seed(r,info=roll.standing(raw,t[0],b['order'].argsort(),800))
    w,d=r.world,r.data
    m=w.model
    assert m.opt.timestep==.0005
    saved=np.concatenate((r.world.previous[None],z['mit']))
    delay=np.repeat([8,0,0,11 if kind=='fit1' else 0],4)
    at=(rel+250000)//500000
    count=40*(len(t)-1)
    cmd=np.searchsorted(at,np.arange(count)[:,None]-delay,'right')
    rows=[]
    found=False
    for k in range(count):
        if not k%40:rows.append(record(r))
        q,v,ff,kp,kd,lim=saved[cmd[k],np.arange(16)].T
        limit=np.minimum(lim,w.limit)
        d.ctrl[w.ai]=np.clip(ff+kp*(q-d.qpos[w.qi])+kd*(v-d.qvel[w.vi]),-limit,limit)
        mj.mj_step(m,d)
        if d.ncon and not found:
            assert np.all(d.contact.dim==(6 if mm else 3))
            if mm:np.testing.assert_allclose(d.contact.friction[:,3:],mm*.001)
            found=True
    rows.append(record(r))
    assert found
    print(name,kind,mm,init,count,np.max(abs(rows-z['sim'])),flush=True)
    np.testing.assert_array_equal(rows,z['sim'])
