"""SE2-only SR9 rollouts with different histories and actuation clock origins."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import json,sys
import numpy as np
import mujoco as mj
from s2r import yaw,tilt_error
from s2r.native import record
from s2r_contact import transfer,policy_clock,policy_closed
from s2r_jointloop import phase as prior
from s2r_jointloop.phase_period import phasor,paired
from s2r_rgb.inputs import MS,require,write,sha
from s2r_traction.grid import csv_out

WORK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_initial/autonomous'
STEP=500_000
FRAME=20*MS
SHIFT=tuple(range(0,-20,-1))
HISTORY=('reset','idle','recent','all')
TRAIN=prior.TRAIN
TEST=prior.TEST
W=prior.WHEELS
L=prior.LEGS
ARMS=list(prior.contact.NAMES)


def score_key(x):
    require(set(x)==set(TRAIN),'training groups only')
    return .6*x['D1']+.15*x['CL2']+.15*x['CR1']+.10*max(x.values())


def idle_start(t,u,onset):
    i=np.flatnonzero((t<onset)&np.any(u!=0.,axis=1))
    j=i[-1]+1 if len(i) else 0
    require(t[j]<onset and np.all(u[j]==0),'no idle')
    return int(t[j])


def schedule(t,u,board,first,mode,shift):
    require(mode in HISTORY and shift in SHIFT and np.all(np.diff(board)==FRAME),'schedule')
    onset=board[0]+10*FRAME
    start=int(board[0]+shift*STEP)
    if mode!='reset':
        wanted=t[0] if mode=='all' else idle_start(t,u,onset) if mode=='idle' else onset-2_000*MS
        origin=first+shift*STEP if mode=='all' else start
        start=int(wanted+(origin-wanted)%FRAME)
    require(t[0]<=start<=board[0],'outside history')
    return np.arange(start,board[-1]+1,FRAME,dtype=np.int64)


def requests(t,u,ticks,guard):
    require(len(u)==len(t) and u.shape==(len(t),3) and not u[0].any() and
        (np.diff(t)>0).all() and (np.diff(ticks)>0).all() and guard>=0,'input')
    q=t.searchsorted(ticks-guard)-1
    use=q>=0
    require(use.any() and max(ticks[use]-t[q[use]])<=100*MS,'command gap')
    return u[np.maximum(q,0)],q


def controller(t,u,clock,guard):
    # The inherited constructor precomputes a yaw-only dummy schedule, never used for motion.
    # All routing flags and targets are replaced by the actual three-component commands before step one.
    blank=dict(cmd_board_ns=clock,cmd=np.zeros((len(clock),3)))
    a=transfer.Independent(blank,clock,[1.,0.,1.,0.,0.],'sr9')
    ticks=np.r_[a.ticks[0]+np.arange(-300,0)*10*MS,a.ticks]
    cmd,ii=requests(t,u,ticks,guard)
    with patch.object(policy_clock,'WORK',WORK):
        a.shaped=policy_clock.smooth(cmd,True)[300:]
    a.walking,a.fire=policy_closed.cycle(a.shaped)
    a.filtered=a.shaped[:,2]
    a.actor=policy_closed.Instrument(a,'limited')
    return a,ii


def trajectory(t,u,board,first,mode,shift,guard):
    clock=schedule(t,u,board,first,mode,shift)
    a,idx=controller(t,u,clock,guard)
    want,rem=np.divmod(board-clock[0],STEP)
    ticks=np.unique(np.r_[want,want+(rem>0)])
    require(ticks[0]>=0 and ticks[-1]<=40*len(clock),'state window')
    stash=[];count=0;at=0
    forward=mj.mj_step
    def tap(m,d):
        nonlocal count,at
        if at<len(ticks) and count==ticks[at]:
            stash.append(record(a))
            at+=1
        forward(m,d)
        count+=1
    history=[]
    with patch.object(mj,'mj_step',tap):
        for _ in clock:
            history.append(record(a))
            a.step(None)
    if at<len(ticks) and ticks[at]==count:stash.append(record(a))
    require(len(stash)==len(ticks) and count==40*len(clock) and a.world.model.opt.timestep==.0005,'tick')
    before=np.asarray(stash)[ticks.searchsorted(want)]
    if np.any(rem):
        after=np.asarray(stash)[ticks.searchsorted(want+(rem>0))]
        state=before+(after-before)*(rem[:,None]/STEP)
        state[:,3:7]/=np.linalg.norm(state[:,3:7],axis=1,keepdims=True)
    else:state=before
    names=list(a.actor.driver.walk.names)
    order=[names.index(n) for n in ARMS]
    return dict(board=board,sim=state,predict=prior.project(state,order),history=history,
        phase_ns=rem,clock=clock,request_idx=idx,ticks=a.ticks,shaped=a.shaped,walking=a.walking,
        control=a.fire,mit=np.array(a.targets),names=names)


def align_shift(v):
    """Represent an arbitrary rounded MIT phase on the previous 10 ms grid."""
    require(v%STEP==0,'grid')
    return int((v//STEP)%20)-20 if v%(10*MS) else 0


@lru_cache(maxsize=6)
def source(inputs,n):
    raw,y,lag,fp,truth,imu,old=prior.read(inputs,n)
    board=y['board']
    onset=y['edges'][0,0]
    t=raw['cmd_board_ns'];u=raw['cmd']
    origin=raw['turn_command_board_ns'][0,0]-200*MS if n=='D2' else board[0]
    observed=align_shift(prior.steer.before(raw['target_board_ns'],raw['target'],board[0]))
    require(onset-board[0]==200*MS and lag==1450,'original clock')
    return t,u,y,lag*1000,origin,observed,truth,imu,fp,old


def rms(x):return float(np.mean(x*x)**.5)


def review(inputs,n,mode,shift):
    t,u,y,guard,origin,obs,truth,imu,fp,old=source(inputs,n)
    x=trajectory(t,u,y['board'],origin,mode,shift,guard)
    board=x['board'];state=x['sim'];hist=np.array(x['history'])
    pre=int(board[0]-x['clock'][0])
    if mode=='reset' and shift==0:
        with np.load(fp) as d:
            for k,v in [('sim',state),('sim_mit',x['mit']),('shaped',x['shaped']),('board',board)]:
                np.testing.assert_array_equal(d[k],v)
    ang=yaw(state[:,[4,5,6,3]])
    angle=np.degrees(ang-ang[0]-y['angle'])
    tilt=tilt_error(state[:,[4,5,6,3]],imu[:,6:10])
    gyro=state[:,7:10]-imu[:,3:6]
    e=x['predict']-truth
    axes=np.sqrt(np.mean(e**2,axis=0))
    pose=np.degrees(np.arccos(np.clip(1.-2*np.sum(hist[:,4:6]**2,axis=1),-1.,1.)))
    stable=bool(min(hist[:,2])>.25 and max(pose)<45.)
    if mode=='reset' and shift==0:
        np.testing.assert_allclose(axes,old['per_axis_rmse_rad_or_rad_s'],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(rms(angle),old['yaw_rmse_deg'],rtol=0,atol=1.e-12)
    info=dict(source=n,mode=mode,tick=shift,phase_ms=shift*.5,prior_tick=obs,history_ms=pre/MS+200,
         idle_ms=float((y['edges'][0,0]-idle_start(t,u,y['edges'][0,0]))/MS),
         censored=int(idle_start(t,u,y['edges'][0,0])==t[0]),interpolated_ns=int(max(x['phase_ns'])),
         leg=rms(e[:,L]),wheel=rms(e[:,W]),yaw=rms(angle),gyro=rms(gyro),tilt=rms(tilt),
         final_yaw=float(np.median(angle[-25:])),max_leg=float(max(axes[L])),max_wheel=float(max(axes[W])),
         passed=int(sum(axes<=prior.LIMIT)),stable=stable,peak_tilt=float(max(pose)),
         worst_height=float(min(hist[:,2])),n=len(e),missing_prefix=int(sum(x['request_idx']<0)))
    info['loss']=(info['leg']/.05+info['wheel']/2.+info['gyro']/.2+info['yaw']/4.+info['tilt']/1.
                  +(0. if stable else 1.e3))
    stages=[]
    for j,edge in enumerate(y['edges']):
        tag=n+'LR'[j] if n[0]=='D' else n
        use=prior.part(board,edge)
        z=x['predict'][use][:,W]
        real=truth[use][:,W]
        f=prior.frequency(real)
        seconds=np.arange(len(real))*.02
        pairs=paired(phasor(seconds,real,f),phasor(seconds,z,f))
        valid=[p for p in pairs if p['drift_deg'] is not None]
        start=[p['start_deg'] for p in valid]
        coherent=len(start)==4
        values=np.exp(1j*np.radians(start))
        stages.append(dict(name=tag,source=n,mode=mode,tick=shift,observed_hz=f,predicted_hz=prior.frequency(z),
            strong=len(valid),start_deg=float(np.angle(values.mean(),deg=True)) if coherent else None,
            coherence=float(abs(values.mean())) if coherent else None,
            drift_deg=float(np.mean([p['drift_deg'] for p in valid])) if coherent else None,
            span=pairs[0]['span'],leg=rms(e[use][:,L]),wheel=rms(z-real)))
    x.update(actual=truth,imu=imu,edges=y['edges'],angle_error=angle,gyro_error=gyro,tilt_error=tilt)
    return info,stages,axes,x


def run_case(job):
    inputs,n,mode,shift,save=job
    if save is None:require(n in TRAIN,'training only')
    info,stages,axes,x=review(inputs,n,mode,shift)
    if save and save!='metrics':
        p=save/(n+'_'+mode+'_'+str(shift)+'.npz')
        with p.open('xb') as f:np.savez_compressed(f,**x)
    return info,stages,axes.tolist()


def rank(rows):
    table={(r['source'],r['mode'],r['tick']):r for r in rows}
    require({r['source'] for r in rows}==set(TRAIN),'wrong split')
    scores=[]
    for h in HISTORY:
        for s in [*SHIFT,'prior']:
            idx=lambda n:table[n,h,s if s!='prior' else table[n,'reset',0]['prior_tick']]
            ratios={n:idx(n)['loss']/table[n,'reset',0]['loss'] for n in TRAIN}
            scores.append(dict(mode=h,tick=s,rank=score_key(ratios),**ratios))
    def best(tag):
        return min((r for r in scores if r['tick']==tag or (tag=='free' and r['tick']!='prior')),key=lambda r:r['rank'])
    return dict(fixed=best(0),adjusted=best('prior'),selected=best('free'),ranking=scores)


def first(inputs,out):
    out.mkdir()
    write(out/'plan.json',dict(script=sha(Path(__file__)),training=TRAIN,hold=TEST,
           shift=SHIFT,modes=HISTORY,period_ns=FRAME,step_ns=STEP,
           loss='leg/.05+wheel/2+gyro/.2+yaw/4+tilt; unstable adds 1000',
           rank='weighted normalized .60/.15/.15 plus .10 worst',case_count=3*len(SHIFT)*len(HISTORY)))
    jobs=[(inputs,n,h,k,None) for n in TRAIN for h in HISTORY for k in SHIFT]
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(run_case,jobs))
    write(out/'train.json',results)
    v=rank([x[0] for x in results])
    print({k:v[k] for k in ('fixed','adjusted','selected')},flush=True)
    write(out/'freeze.json',dict(v,training=sha(out/'train.json'),plan=sha(out/'plan.json')))


if __name__=='__main__':
    *sources,out=map(Path,sys.argv[1:])
    first(tuple(sources),out)
