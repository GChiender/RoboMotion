"""Offline initialized vs fully simulated standing. No post-cutoff observed states for policy inputs."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys
import numpy as np
import mujoco as mj
from s2r_traction import grid
from s2r_contact import transfer,policy_forecast as pf
from s2r_initial.state import cut,dyn
from s2r_clock import select_frame as sf
from s2r_contact.catalog import sha,require,load,read,write,csv_out
from . import loop
from .pair import TRAIN,TEST,FAMILIES,PLAN
from .loop import p,e,a

KINDS=('sr9','fit1')
ROLL=(0,1,3,6)

def spec(mm):
    require(mm in ROLL,'rolling')
    return (.7,.005,.90,100.,.001*mm,0.)

def anchor(q,tau):
    require(q.shape==tau.shape==(4,) and np.isfinite(q+tau).all(),'hold')
    return np.clip(q,-12.5,12.5)+tau/pf.prior.CFG['cutoff_kp']

def cutpoints(p,d,end):
    return sorted(set(t+k for t in p for k in d if k and 0<=t+k<=end))

def create(request,board,guard,delta,physical,*,kind,mm):
    require(kind in KINDS and physical is None,'model')
    params=grid.W if kind=='fit1' else (1.,0.,1.,0.,0.)
    original=transfer.Independent
    old=transfer.set_spin
    def apply(m,x):
        old(m,x)
        grid.apply(m,spec(mm))
    def build(blank,clock,_,base):return original(blank,clock,params,base)
    with patch.object(transfer,'Independent',build),patch.object(transfer,'set_spin',apply):
        r,idx=e.create(request,board,guard,delta)
    model=r.world.model
    require(np.all(r.delay[-4:]==int(2*params[-1])) and np.all(r.delay[:4]==8),'wheel delay')
    require(r.data.ncon>=1 and np.all(r.data.contact.dim==(6 if mm else 3)),'bad contact')
    if mm:np.testing.assert_allclose(r.data.contact.friction[:,3:],.001*mm)
    return r,idx

def standing(raw,t,order,g):
    prev=cut(raw,t)
    stamps=sf.observed(prev,t)[-5:]
    j=prev['target_board_ns'].searchsorted(stamps)
    require(len(j)==5 and min(j)>0 and np.all(np.diff(j)==10),'prior phase')
    hist=prev['target'][j-1][:,order,:6]
    inp=sf.s.make_input(prev,stamps,order,hist,g)[0]
    health=prev['state'][-1]
    require(np.all(health[:,5]==4096) and not health[:,6].any(),'fault')
    prior=prev['target'][-1,order,:6]
    require(np.all(prior[12:,4]==5.) and np.all(hist[:,12:,4]==5.),'not standing')
    return dict(imu=prev['imu'][-1].copy(),state=health[order,:2].copy(),prev=prior.copy(),history=inp,
                last=[int(prev[k+'_board_ns'][-1]) for k in ['imu','state','target']])

def seed(r,*,info):
    w,d=r.world,r.data
    require(not r.walking[0],'not stationary')
    epoch=d.time
    mj.mj_resetData(w.model,d)
    d.qpos[:3]=0.
    d.qpos[3:7]=info['imu'][[9,6,7,8]]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qpos[w.qi]=info['state'][:,0]
    d.qvel[:3]=0.
    d.qvel[3:6]=info['imu'][3:6]
    d.qvel[w.vi]=info['state'][:,1]
    mj.mj_kinematics(w.model,d)
    d.qpos[2]=dyn.ground_height(w.model,d)-.003
    d.time=epoch
    mj.mj_forward(w.model,d)
    r.prior_target=w.previous=info['prev'].copy()
    driver=r.actor.driver
    driver.stand.reset()
    driver.walk.reset()
    driver.mode=None
    h=info['history']
    for i in range(5):
        r.actor.feed.action(False,h.omega[i],h.down[i],h.q[i],h.dq[i],[0.,0.,0.],h.previous[i])
    driver.stand._previous=driver.stand.previous_action(w.previous[:12])
    r.actor.feed.stand.anchor=anchor(d.qpos[w.qi[12:]],w.previous[12:,2])
    r.pos,r.vel=d.qpos[w.qi].copy(),d.qvel[w.vi].copy()
    r.omega=d.qvel[3:6].copy()
    r.down=w.gravity()

def one(job):
    inputs,dest,n,kind,mm,measured,guard=job
    raw,b,_,_,clock=a.setup(inputs,n,0,0)
    at=int(b['board'][0])
    info=standing(raw,at,b['order'].argsort(),guard) if measured else None
    if measured:require(max(info['last'])<at,'future')
    mode=f"{kind}_r{mm}_"+('prior' if measured else 'warm')
    z=loop.simulate(p.policy_closed.bare(raw),b['board'],b['lag'],clock,
             loop.ages(dict.fromkeys(FAMILIES,0),'stock'),partial(seed,info=info) if measured else None,
             factory=partial(create,kind=kind,mm=mm),extra=cutpoints)
    with np.load(dest.parent/'自由积分'/(n+'_stock.npz')) as old:
        for k in ['ticks','profile','walking','target_index','fire']:
            np.testing.assert_array_equal(z[k],old[k])
        if mode=='sr9_r0_warm':
            for k in z:np.testing.assert_array_equal(z[k],old[k])
    if measured:
        np.testing.assert_allclose(z['sim'][0,10:26],info['state'][:,0])
        z['last_input_ns']=np.array(info['last'],dtype=np.int64)
    return loop.save(dest,raw,b,z,dict(source=n,mode=mode,kind=kind,rolling_mm=mm,measured=int(measured)))

def run(inputs,prior,folder):
    dest=folder/'滚动对照'
    dest.mkdir()
    guard=load(prior/'取帧/frozen.json')['choice']
    jobs=[(inputs,dest,n,kind,mm,b,guard) for n in TRAIN+TEST for kind in KINDS for mm in ROLL for b in [False,True]]
    write(dest/'design.json',dict(code=sha(Path(__file__)),loop=sha(Path(loop.__file__)),plan=sha(PLAN.with_name('rolling.md')),
         cases=len(jobs),ages=[2.,5.],prefix_us=guard,params=grid.W,roll={str(k):spec(k) for k in ROLL}))
    with ProcessPoolExecutor(max_workers=9) as pool:loop.export(list(pool.map(one,jobs)),dest)

if __name__=='__main__':
    *inputs,prior,folder=map(Path,sys.argv[1:])
    run(tuple(inputs),prior,folder)
