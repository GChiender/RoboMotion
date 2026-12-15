"""Simulate the 400 ms following all four MIT wheel releases, from two past seeds."""
from pathlib import Path
import json,sys,copy
import numpy as np
import mujoco as mj
from s2r_rate.load_run import source,predict,base,AXES,verify_model,real,replay,held,LAG,STEP,MS,sample
from s2r_coast.load_contact import points,jac
from s2r_transfer.sessions import NAMES,URDF,SHA
from .factor import HERE,read,save,require,sha
from . import coast_source,coast,state

COAST=HERE.parent/'coast/正式'
MODES=['zero','velocity','depth','both']
def world():
    # Build a clean SR9 via the frozen runner. No simulation state is imported.
    r,a=source('D7')
    _,rec,_=predict('D7',r,dict(a,t=a['t'][:2]),{0})
    w=rec['world']
    require(sha(URDF)==SHA and w.model.opt.timestep==.0005 and STEP==500000,'plant')
    require(np.array_equal(LAG,np.repeat([4*MS,0],[4,12])),'lag settings')
    return w,verify_model(w.model,AXES)

def initialize(w,ids,imu,q,v,mode):
    m=w.model
    d=mj.MjData(m)
    d.qpos[:3]=0
    quat=imu[[9,6,7,8]]
    require(abs(np.linalg.norm(quat)-1)<.02,'quat')
    d.qpos[3:7]=quat/np.linalg.norm(quat)
    d.qpos[w.qi]=q;d.qvel[w.vi]=v;d.qvel[3:6]=imu[3:6]
    mj.mj_forward(m,d)
    mid,edge=points(m,d,ids)
    velocity=state.correction(jac(m,d,ids,mid),d.qvel)
    d.qpos[2]=-edge[:,2].min()-int(mode>=2)*.002
    if mode%2:d.qvel[:3]=velocity
    mj.mj_forward(m,d)
    e=points(m,d,ids)[1]
    require(abs(e[:,2].min()+int(mode>=2)*.002)<1e-8 and .30<d.qpos[2]<.9,'placement')
    d.qacc_warmstart[:]=0
    return d,np.ptp(e[:,2])*1000

def vertical(q):
    x,y,z,w=(q/np.linalg.norm(q,axis=1)[:,None]).T
    return np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1)

def evaluate(w,ids,row,locks):
    key=row['key'];rec=dict(session=key[0],on=int(row['on']))
    hold=int(row['hold']);limit=int(row['limit']);sign=int(row['sign'])
    data,meta=coast_source.read(rec,limit,locks)
    require(not any(x['unequal'] for x in meta),'mirror')
    jt,j,_=data['state'];it,imu,_=data['imu'];mt,u,_=data['target']
    p=base.order(NAMES,AXES)
    j=j[:,p];u=u[:,p]
    require(not np.any(j[:,:,6]),'joint fault')
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)
    expected=truth[-1,0]*sign
    require(abs(expected-float(row['mit_400']))<1e-6 and abs(truth[-1,1]*sign-float(row['projected_yaw']))<1e-5,'anchor')
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    jt0=jt[st]
    v=np.c_[j[st,:12,0],j[st,12:,1]]
    q=mt.searchsorted(hold)
    require(mt[q]==hold and not np.any(u[q,12:,1]) and (u[q,12:,4]==5).all(),'holding')
    for lead in (0,120):
        ii=state.before(it,hold-lead*MS,10*MS)
        at=it[ii]
        jj=state.before(jt,at,4*MS)
        for times,dt in ((it,10),(jt,4),(mt,4)):
            block=times[times.searchsorted(at-4*MS)-1:times.searchsorted(t[-1])+1]
            require(not (np.diff(block)>dt*MS).any(),'gap')
        grid=np.arange(at,max(t[-1],jt0[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        for mode in range(4):
            initial,gap=initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],mode)
            x,tau=replay(w,initial,tape)
            view=sample(grid,x,t,STEP)
            virtual=np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]]
            angles=coast.angles(t,virtual)
            tilt=np.degrees(np.arccos(np.clip((vertical(virtual[:,6:])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            axes=sample(grid,x,jt0,STEP)
            err=np.c_[axes[:,10:22],axes[:,38:42]]-v
            common=dict(key=key,session=key[0],lead=lead,model=mode,setting=MODES[mode])
            rms=real.rms
            sim=sign*angles[-1,0]
            score=dict(**common,sign=sign,peak=float(row['peak']),original_trial=row['trial'],seed=at,feedback=jt[jj],hold=hold,
                lag_imu_ms=(hold-lead*MS-at)/MS,lag_state_ms=(at-jt[jj])/MS,
                start_z=initial.qpos[2],vx=initial.qvel[0],vy=initial.qvel[1],vz=initial.qvel[2],gap_mm=gap,
                start_ns=t[0],end_ns=t[-1],count=len(t),feedback_count=len(jt0),target=real.fingerprint(grid,tape),
                measured=expected,sim=sim,err=sim-expected,abs_deg=abs(sim-expected),true_yaw=truth[-1,1]*sign,
                predicted_yaw=angles[-1,1]*sign,sign_match=int(np.sign(expected)==np.sign(sim)),
                yaw_rms=rms(truth[:,1]-angles[:,1]),tilt=rms(tilt),peak_tilt=max(tilt),
                leg=rms(err[:,:12]),wheel=rms(err[:,12:]),gyro=rms(view[:,7:10]-z[:,3:6]),trace=real.fingerprint(x,tau))
            details=[dict(**common,axis=k,unit='rad' if n<12 else 'rad/s',rmse=rms(err[:,n]),bias=err[:,n].mean(),
                        peak=np.max(abs(err[:,n]))) for n,k in enumerate(AXES)]
            curve=[dict(**common,stamp=stamp,ms=(stamp-hold)/MS,measured=sign*truth[n,0],sim=sign*angles[n,0],
                        tilt=tilt[n],real_wz=z[n,5],sim_wz=view[n,9]) for n,stamp in enumerate(t)]
            yield score,details,curve

def run(dest):
    source_rows=[r for r in read(COAST/'动作.csv') if r['grade']=='全段']
    require(len(source_rows)==13,'complete pulses')
    locks=json.loads((COAST/'补充来源.json').read_text())
    prior=locks.copy()
    w,ids=world()
    stats=[];detail=[];curve=[]
    dest.mkdir()
    for session in ('C','D'):
        for row in source_rows:
            if row['session']!=session:continue
            for s,a,b in evaluate(w,ids,row,locks):
                stats.append(s);detail.extend(a);curve.extend(b)
            print(row['key'],stats[-8]['measured'],stats[-8]['sim'],flush=True)
        if session=='C':
            best=state.rank(stats)
            save(dest/'选型.csv',stats)
            with (dest/'选型.json').open('x') as f:json.dump(dict(choice=best,sha256=sha(dest/'选型.csv')),f)
    require(prior==locks and len(stats)==104 and len(detail)==1664,'source scope')
    save(dest/'回放.csv',stats);save(dest/'关节.csv',detail);save(dest/'转角.csv',curve)
    groups=[]
    for session in ('C','D'):
        for lead in (0,120):
            baseline=None
            for m in range(4):
                subset=[s for s in stats if s['session']==session and s['lead']==lead and s['model']==m]
                mean={k:float(np.mean([x[k] for x in subset])) for k in ('abs_deg','leg','wheel','tilt','gyro')}
                if m==0:baseline=mean
                groups.append(dict(session=session,lead=lead,model=m,chosen=int(m==best),count=len(subset),
                    signs=sum(r['sign_match'] for r in subset),**mean,better=int(all(v<baseline[k] for k,v in mean.items()))))
    save(dest/'合计.csv',groups)
    print('selected',MODES[best],len(detail))
if __name__=='__main__':run(Path(sys.argv[1]))
