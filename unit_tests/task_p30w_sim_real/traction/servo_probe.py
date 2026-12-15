"""SR12 offline wheel-drive and contact diagnostics. Old aborted turns only."""
from pathlib import Path
import sys
import copy
from dataclasses import replace
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'policy'))
import turn_cases as tc
from turn_cases import require, dyn, gravity, step_observed, MS, Driver
from turn_summary import scrub

MJ = dyn.mj
ARMS = ('base','floor','mu','mu_stop','free','free_stop','half','half_stop',
        'lag','half_lag','mid','half_mid')
WHEELS = tuple(dyn.JOINTS[3::4])
GEOMS = tuple(n.replace('_joint','_0') for n in WHEELS)
ROOT = tc.SOURCE / '转向接触与制动复验'
BASE = tc.OUT / '闭环复算'


def recipe(tag):
    require(tag in ARMS,'unknown case')
    return dict(tag=tag, stop=tag.endswith('_stop'), gain=.5 if tag.startswith('half') else 1.,
                lag_ms=6 if tag.endswith('lag') else 4.5 if tag.endswith('mid') else 0,
                floor=0. if tag=='floor' else .5, wheel=.5 if tag.startswith('mu') else .7,
                passive=0. if tag.startswith('free') else 1.)


def change_model(m, r):
    m.geom('floor').friction[0]=r['floor']
    for name,g in zip(WHEELS,GEOMS):
        m.geom(g).friction[0]=r['wheel']
        m.dof_damping[m.joint(name).dofadr[0]]=r['passive']


def prepare(model,r):
    m=copy.copy(model)
    require(m.geom('floor').friction[0]==.5 and all(m.geom(g).friction[0]==.7 for g in GEOMS)
            and all(m.dof_damping[m.joint(j).dofadr[0]]==1 for j in WHEELS),'plant changed')
    if not r['stop']:
        change_model(m,r)
    return m


def apply_stop(m,r,t,zero):
    if r['stop'] and t>=zero:
        change_model(m,r)
        return True
    return False


def effective(u,r,t,stand):
    v=u.copy()
    require(v.shape==(16,6) and np.isfinite(v).all() and not v[3::4,2:4].any()
            and np.isin(v[3::4,4],[3,5]).all(),'wheel MIT semantics')
    if not r['stop'] or t>=stand:
        v[3::4,4]*=r['gain']
    return v


def active_indices(times,grid,delay):
    active=times.searchsorted(grid[:,None]-delay,'right')-1
    require(active.min()>=0 and np.all(np.diff(times)>0),'insufficient command history')
    return active


def history(c,lag):
    before,frames=c['pre_t'],c['pre_u']
    t0=c['t0']
    require(before[-1]<=t0 and np.all(np.diff(before)>0),'noncausal history')
    if before[0]<=t0-round(lag*MS):
        return before,frames
    _,w=tc.native(tc.SOURCE,c['name'])
    t=w['raw_target_send_ns']
    first=t.searchsorted(t0-round(lag*MS),'right')-1
    last=t.searchsorted(t0,'right')
    require(first>=0 and np.array_equal(t[last-len(before):last],before),'missing history')
    raw=w['raw_target'][first:last,:,:6]
    np.testing.assert_array_equal(raw[-len(before):],frames)
    return t[first:last],raw


class ReplayStop:
    """Apply the time-dependent intervention to the private independent replay."""
    def __init__(self,r,zero_offset):
        self.r=r
        self.offset=int(zero_offset)
        self.applied=None

    def __getattr__(self,key):
        return getattr(MJ,key)

    def mj_step(self,m,d):
        ns=round(d.time*1e9)
        if self.applied is None and apply_stop(m,self.r,ns,self.offset):
            self.applied=ns
        MJ.mj_step(m,d)


class Loads:
    """Sample the Euler solver's pre-integration contact forces on a 5 ms clock."""
    def __init__(self,m,t0):
        self.floor=m.geom('floor').id
        self.idx={m.geom(g).id:i for i,g in enumerate(GEOMS)}
        self.next=t0
        self.rows=[]
        self.wrench=np.empty(6)

    def observe(self,m,d,ns):
        if ns<self.next:
            return
        require(ns==self.next,'solver sampling time drift')
        self.next+=5*MS
        normal=np.zeros(4)
        tangential=np.zeros(4)
        mu=m.geom(next(iter(self.idx))).friction[0]
        other=0.
        for j,contact in enumerate(d.contact):
            a,b=contact.geom
            if a!=self.floor and b!=self.floor:
                continue
            g=b if a==self.floor else a
            MJ.mj_contactForce(m,d,j,self.wrench)
            if g not in self.idx:
                other+=self.wrench[0]
                continue
            require(contact.dim==3 and np.all(contact.friction[:2]==mu),'contact mixing changed')
            k=self.idx[g]
            normal[k]+=self.wrench[0]
            tangential[k]+=np.hypot(*self.wrench[1:3])
        self.rows.append((int(ns),mu,other,*normal,*tangential))


def roll(record,card,original,tag,end):
    # Independent extension of the SR11 causal clock, checked against dyn.simulate.
    r=recipe(tag)
    require(dyn.model_fingerprint(original)==card['profiles']['ref_j']['fingerprint'],
            'different source plant')
    bot=replace(original,model=prepare(original.model,r))
    zero=record['bounds'][3]
    stand=record['stand']
    before,prefix=history(record,r['lag_ms'])
    c=scrub(record)
    t0=c['t0']
    require(t0<end<=c['end'],'bad time horizon')
    order=c['order']
    reverse=np.argsort(order)
    params=copy.deepcopy(card['effective_parameters'])
    for n in WHEELS:
        require(params[n]==dict(delay_ms=0,extra_damping_nm_s_rad=0),'unexpected wheel prior')
        params[n]['delay_ms']=r['lag_ms']
    delay,drag=dyn.parameter_arrays(params)
    np.testing.assert_array_equal(delay,np.tile([4*MS,0,0,round(r['lag_ms']*MS)],4))
    driver=Driver()
    warm=c['warm']
    for k in range(warm):
        step_observed(driver,c,k,True,False)
    ticks=c['ticks'][warm:np.searchsorted(c['ticks'],end,side='right')]
    # Leg timing is fixed. Only the wheels may have an additional delay.
    times=np.r_[before,ticks]
    frames=np.zeros((len(times),16,6))
    frames[:len(before)]=[effective(u,r,t,stand) for t,u in zip(before,prefix)]
    raw=[]
    prefix_change=np.any(np.diff(prefix[:,::4,:],axis=0)!=0,axis=(1,2))
    events=np.r_[ticks,ticks+4*MS,before[1:][prefix_change]+4*MS]
    # A wheel update occurs on each walking tick and once when switching to stand.
    modes=c['mode'][warm:warm+len(ticks)]
    wheel_event=modes|np.r_[False,modes[:-1]]
    if r['lag_ms'] and len(ticks):
        require(not np.any(np.diff(prefix[:,3::4,:],axis=0)), 'unexpected moving prehistory')
        events=np.r_[events,ticks[wheel_event]+delay[3]]
    grid=np.unique(np.r_[np.arange(t0,end,dyn.STEP_NS,dtype=np.int64),
                         events[(events>=t0)&(events<=end)],np.int64(end)])
    active=active_indices(times,grid,delay)
    m=copy.copy(bot.model)
    mj=dyn.mj
    d=mj.MjData(m)
    joint=[m.joint(n).id for n in dyn.JOINTS]
    qi,vi=m.jnt_qposadr[joint],m.jnt_dofadr[joint]
    ai=[m.actuator('motor_'+n).id for n in dyn.JOINTS]
    m.dof_damping[vi]+=drag
    initial=c['initial']
    quat=initial['imu'][[9,6,7,8]]
    d.qpos[:3]=0.
    d.qpos[3:7]=quat/np.linalg.norm(quat)
    d.qvel[3:6]=initial['imu'][3:6]
    d.qpos[qi],d.qvel[vi]=initial['q'],initial['dq']
    mj.mj_kinematics(m,d)
    d.qpos[2]=dyn.ground_height(m,d)
    state=np.empty((len(grid),39))
    cols=np.arange(16)
    def at(stamp,i):
        # Interpolate between simulated solver states available by this inference tick.
        j=int(grid.searchsorted(stamp))
        require(t0<=stamp<=grid[i] and j<=i,'noncausal state')
        if grid[j]==stamp:
            return state[j]
        alpha=(stamp-grid[j-1])/(grid[j]-grid[j-1])
        return state[j-1]+alpha*(state[j]-state[j-1])
    update=0
    loads=Loads(m,t0)
    onset=None
    for i,t in enumerate(grid):
        state[i,:16]=d.qpos[qi]
        state[i,16:32]=d.qvel[vi]
        state[i,32:35]=d.qvel[3:6]
        state[i,35:]=d.qpos[[4,5,6,3]]
        if update<len(ticks) and ticks[update]==t:
            k=warm+update
            x=at(c['state_time'][k],i)
            if c['imu_time'][k]<t0:
                require(update==0,'late prehistory')
                imu=initial['imu'][3:10]
            else:
                imu=at(c['imu_time'][k],i)[32:]
            frame=driver.step(c['mode'][k],imu[:3],gravity(imu[3:]),x[:16][order],
                              x[16:32][order],c['yaw'][k],c['pre_u'][-1,order] if update==0 else None)
            raw.append(frame.copy())
            frames[len(before)+update]=effective(frame[reverse],r,t,stand)
            update+=1
        if t==end:
            break
        pos,vel,ff,kp,kd,cap=frames[active[i],cols].T
        cap=np.minimum(bot.limits,cap)
        d.ctrl[ai]=np.clip(ff+kp*(pos-state[i,:16])+kd*(vel-state[i,16:32]),-cap,cap)
        m.opt.timestep=(grid[i+1]-t)*1e-9
        if onset is None and r['stop'] and apply_stop(m,r,t,zero):
            onset=int(t-t0)
        mj.mj_step(m,d)
        loads.observe(m,d,t)
    require(update==len(ticks) and not any(x.number for x in d.warning),'integration error')

    replay=ReplayStop(r,zero-t0)
    with patch.object(dyn,'mj',replay):
        sim=dyn.simulate(bot,t0,end,initial,times,frames,parameters=params)
    require(replay.applied==onset,'different intervention time')
    for field,x in [('t_ns',grid),('q',state[:,:16]),('dq',state[:,16:32]),
                    ('effective_command_index',active)]:
        np.testing.assert_array_equal(sim[field],x)
    np.testing.assert_allclose(sim['gyro'],state[:,32:35],atol=1e-11,rtol=0)
    np.testing.assert_allclose(sim['quat_xyzw'],state[:,35:],atol=1e-11,rtol=0)
    return np.stack(raw),frames[len(before):,order],sim,loads.rows
