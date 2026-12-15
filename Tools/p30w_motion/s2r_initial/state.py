"""Once-only initialization of a free-base MuJoCo rollout from a sealed board-clock prefix."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import mujoco as mj
from s2r_jointloop import phase as p
from s2r_contact.policy import TIMING,prior
from s2r_traction import speed
from s2r.native import record
from s2r import yaw
from s2r_rgb.inputs import MS,require,sha
from policy_live import dyn

STREAMS=('state','target','imu')
LIMITS=(4,4,10)


def last(t,at,budget):
    t=np.asarray(t)
    i=t.searchsorted(at)-1
    require(i>=0 and np.all(np.diff(t)>0) and 0<at-t[i]<=budget,'time')
    return i


def window(t,i,n):
    require(0<=i<len(t) and type(n) is int and n>0 and n%20==0,'window')
    j=i+n//20
    require(j<len(t) and np.all(np.diff(t[i:j+1])==20*MS),'incomplete future')
    return np.arange(i+1,j+1)


def cut(data,t):
    snap={}
    for k,limit in zip(STREAMS,LIMITS):
        key=k+'_board_ns'
        n=last(data[key],t,limit*MS)+1
        for field in (k,key):
            snap[field]=data[field][:n].copy()
    return snap


def velocity(v,mode):
    require(mode in ('zero','z','xyz'),'unsupported speed')
    return np.array(v)*dict(zero=[0,0,0],z=[0,0,1],xyz=[1,1,1])[mode]


def updates(y,n):
    ids=np.flatnonzero(np.diff(y[:,:,:2],axis=0).any(axis=(1,2)))+1
    require(len(ids)>=n and ids[-1]>=len(y)-10,'truncated MIT')
    j=ids[-n:]
    h=y[j[0]-1:,:,6]
    require(np.all(h==h[:,:1]) and np.all(np.diff(h[:,0])%200==1) and np.all(np.diff(j)==10),'MIT discontinuity')
    return j


def only_command(data):
    require(set(data)=={'cmd','cmd_board_ns'},'command channel')
    return data


@lru_cache(maxsize=6)
def source(inputs,n):
    raw,y,lag,fp,actual,imu,old=p.read(inputs,n)
    with np.load(fp) as z:
        direction=[list(z['axis_names']).index(k) for k in p.contact.NAMES]
        base={k:z[k] for k in ('board','sim','sim_mit','fired','axis_names','tick_ns','shaped')}
        base['actual']=actual
        base['imu']=imu
        base['edges']=y['edges']
        base['lag']=lag
        base['order']=np.array(direction)
        base['proof']=old['proof']
    if n.startswith('D'):
        with np.load(inputs[1]) as z:
            for k in STREAMS:
                key=k+'_host_mono_ns'
                raw[key]=z[key]
    return raw,base


def runner(inputs,n,params=p.BASE):
    raw,base=source(inputs,n)
    x=only_command(p.policy_closed.bare(raw))
    sim=p.independent(x,base['board'],base['lag'],params)
    np.testing.assert_array_equal(sim.fire,base['fired'])
    np.testing.assert_array_equal(sim.shaped,base['shaped'])
    require(list(sim.actor.driver.walk.names)==list(base['axis_names']),'joint names')
    return sim


def estimate(prefix,t,start,order):
    u,c,w=prefix['imu_board_ns'],prefix['state_board_ns'],prefix['target_board_ns']
    im,s,y=prefix['imu'],prefix['state'],prefix['target']
    require(all(clock[-1]<t for clock in (u,c,w)),'future prefix')
    require(np.all(s[-1,:,5]==4096) and not s[-1,:,6].any() and np.isfinite(s[-1]).all(),'joint health')
    quiet=speed.anchor(u,im,c,s,start)
    a=quiet-600*MS
    for stamps,limit in zip((c,w,u),LIMITS):
        require(np.max(np.diff(stamps[stamps.searchsorted(a):]))<=limit*MS,'gap in prefix')
    ix=u>=a
    acc,_=speed.inertial(u[ix],im[ix],quiet)
    v=speed.integral(u[ix],acc,.50)[-1]
    j=updates(y,5)
    require(np.all(y[j,3::4,4]==3.),'not walking')
    tx=w[j]
    case=dict(t=tx,order=order)
    x,omega,down,_,_=prior.inputs(prefix,case,TIMING)
    q=im[-1,6:10]
    require(abs(np.linalg.norm(q)-1)<.02,'orientation')
    last_imu=np.array([last(u,t-1_500_000,10*MS)])
    return dict(t=int(t),quiet=int(quiet),last=tuple(map(int,[c[-1],w[-1],u[-1]])),
        state=s[-1,order,:2],imu=im[-1],velocity=v,history=x[:,:,:2],times=tx,
        last_gyro=im[last_imu[0],3:6],last_down=-speed.rotate(im[last_imu[0],None,6:10])[0,2],
        omega=omega,down=down,prior=y[j-1][:,order,:6],mit=y[-1,order,:6],
        actual_mit=y[j][:,order,:6])


def history(raw,base,i):
    t=int(base['board'][i])
    snapshot=cut(raw,t)
    est=estimate(snapshot,t,int(base['edges'][0,0]),base['order'].argsort())
    clocks={}
    for k,stamp in zip(STREAMS,est['last']):
        u=raw[k+'_board_ns']; h=raw[k+'_host_mono_ns']
        j=u.searchsorted(stamp)
        lo=u.searchsorted(est['quiet']-600*MS)
        clocks[k]=dict(last_board_ns=stamp,last_rx_ns=int(h[j]),age_ns=t-stamp,
            host20=int(sum(np.diff(h[lo:j+1])>20*MS)),max_rx_ms=float(np.diff(h[lo:j+1]).max()/MS))
    return est,clocks


def install(r,i,est,mode='z',memory=True,dz=0.):
    """Use no post-cutoff measurements. Replace physics and reset all mutable driver state."""
    w,d=r.world,r.data
    n=2*i
    require(est['t']==r.ticks[n]-1_500_000 and n>12,'cutoff')
    f=np.flatnonzero(r.fire[:n])[-5:]
    phase=(est['times']-r.ticks[f])/MS
    require(np.max(abs(phase))<=10 and np.all(r.walking[f]),'history phase')
    require(dz in (-.003,-.0015,0.,.0015),'height')
    w.reset()
    mj.mj_resetData(w.model,d)
    d.qpos[:3]=0.
    d.qpos[3:7]=est['imu'][[9,6,7,8]]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qpos[w.qi]=est['state'][:,0]
    d.qvel[:3]=velocity(est['velocity'],mode)
    d.qvel[3:6]=est['imu'][3:6]
    d.qvel[w.vi]=est['state'][:,1]
    mj.mj_kinematics(w.model,d)
    d.qpos[2]=dyn.ground_height(w.model,d)+dz
    mj.mj_forward(w.model,d)
    d.time=r.epoch+.02*i
    a=r.actor
    a.rows=[]
    a.feed.stand.anchor=None
    require(a.driver is w.actor.driver and a.driver.walk._length==5,'driver reset')
    logits=[]
    if memory:
        for j,k in enumerate(f):
            x=est['history'][j]
            result=a.feed.action(True,est['omega'][j],est['down'][j],x[:,0],x[:,1],r.shaped[k],est['prior'][j])
            logits.append(result)
        a.driver.walk._previous=a.driver.walk.previous_action(est['mit'])
    r.count=i
    r.log=[]
    r.targets=[None]*n
    r.last_state=40*i-1
    r.last_imu=40*i-7
    r.pos=d.qpos[w.qi].copy()
    r.vel=d.qvel[w.vi].copy()
    r.omega=est['last_gyro'].copy()
    r.down=est['last_down'].copy()
    r.prior_target=w.previous=est['mit'].copy()
    return dict(start_h=float(d.qpos[2]),offset_ms=phase.tolist(),observations=np.array(logits))


def rollout(r,i,end,est,mode='z',memory=True,dz=0.):
    require(i<end<=len(r.ticks)//2,'range')
    note=install(r,i,est,mode,memory,dz)
    states=[record(r)]
    xyz=[r.data.qvel[:3].copy()]
    for j in range(i,end-1):
        r.step(None)
        states.append(record(r))
        xyz.append(r.data.qvel[:3].copy())
    return np.array(states),np.asarray(r.targets[2*i:]),np.array(xyz),note
