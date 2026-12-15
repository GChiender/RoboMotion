"""Replay frozen MIT at one fixed cutoff, varying only the history of the SR9 start."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np

from s2r_endtour import motion_run as prior
from s2r_endtour.motion_run import (AXES,COAST,LEADS,LAG,TRAIN,TEST,ABORT,at_joint,coast,
    coast_source,dr,estimated,held,predicted,real,read,rms,sample,save,sha,vertical,write)
from s2r_endtour.motion_settle import transfer
from s2r_endtour.motion_impulse import replay,measured
from s2r_coast.load_contact import points
from .motion import (MS,STEP,OFFSETS,PHASES,plan,states,advance,check,representative)

HERE=prior.HERE.parents[1]/'task_p30w_s2r_obstruction/motion'
PIN='205d534689b44339b724aef5eb6e39a0fbe6e3cb708de0ddd39b70d0870b96f5'
PRIOR='79199fa8690d8ee02f8e5ba90b2261782554f3c54c83e38a8b8a231594b0c5d0'
PHYSICAL=('base','gap',*states(np.zeros((4,4))),'advance','advanced_median',*PHASES[1:])
ARMS=(*PHYSICAL,'middle')
TABLES=('回放','逐轴','前窗','区间')

def pins():
    code=[Path(__file__).with_name(n+'.py') for n in ('motion','motion_run')]
    return {f.name:sha(f) for f in [HERE/'plan.md',*code]}

def verify():
    check(sha(prior.HERE/'SHA256SUMS')==PRIOR and sha(prior.HERE.parent/'SHA256SUMS')==PIN,
          'upstream manifest')
    for line in (prior.HERE/'SHA256SUMS').read_text().splitlines():
        h,file=line.split('  ',1)
        check(sha(real.ROOT/file)==h,'upstream change')
    check(pins()==json.loads((HERE/'frozen.json').read_text()),'frozen design')
    prior.verify()

def placement(w,ids,imu,j):
    return dr.s.initialize(w,ids,imu,j[:,0],j[:,1],0)[0]

def clearances(w,ids,x):
    view=copy(x)
    mj.mj_forward(w.model,view)
    return points(w.model,view,ids)[1][:,2]

def history(w,ids,it,imu,jt,j,mt,u,seed):
    """Consume only causal prefixes. Keep untouched terminal states for the warm arms."""
    check(it[-1]==seed and jt[-1]<=seed and mt[-1]<=seed and
          not j[:,:,6].any() and np.isfinite(imu).all() and np.isfinite(j).all(),'past')
    starts=plan(it,jt,mt,seed)
    warm={}
    pre=[]
    for name,(ii,jj,count) in zip(PHASES[1:],starts,strict=True):
        grid=it[ii]+np.arange(count,dtype=np.int64)*STEP
        tape=held(mt,u[:,:,:6],grid,LAG)
        initial=placement(w,ids,imu[ii],j[jj])
        obs=[]
        def log(step,d):
            obs.append(d.qfrc_constraint[2])
            if step==count-1:
                warm[name]=copy(d)
        x,tau=replay(w,initial,tape,log)
        end=warm[name]
        gap=clearances(w,ids,end)
        last=mt[mt.searchsorted(grid[-1],'right')-1]
        rem=seed-it[ii]-STEP*count
        check(0<=rem<STEP and jt[jj]<=it[ii] and last<seed,'future state')
        pre.append(dict(warm=name,begin=it[ii],joint=jt[jj],last_mit=last,steps=count,
             remaining_ns=rem,first_z=initial.qpos[2],end_z=end.qpos[2],gap=min(gap),
             vx=end.qvel[0],vy=end.qvel[1],vz=end.qvel[2],force=np.mean(obs),
             gyro_error=rms(end.qvel[3:6]-imu[-1,3:6]),leg_error=rms(end.qpos[w.qi][:12]-j[-1,:12,0]),
             wheel_error=rms(end.qvel[w.vi][12:]-j[-1,12:,1]),
             source=real.fingerprint(it[ii:ii+1],imu[ii],jt[jj:jj+1],j[jj]),
             target=real.fingerprint(grid,tape),trace=real.fingerprint(x,tau)))
    proposal=states(np.array([[r[k] for k in ('gap','vx','vy','vz')] for r in pre]))
    m8,_,_=transfer(w,ids,it,imu,jt,j,mt,u,seed)
    z=(0.,0.,0.,0.)
    changes=dict(base=z,gap=(m8['gap'][0],0.,0.,0.),**proposal,
                 advance=z,advanced_median=proposal['median'])
    d0=placement(w,ids,imu[-1],j[-1])
    fresh=j[-1].copy()
    fresh[:,0]=advance(j[-1,:,0],j[-1,:,1],seed-jt[-1])
    d1=placement(w,ids,imu[-1],fresh)
    initial={}
    for name,(gap,*vel) in changes.items():
        d=copy(d1 if name.startswith('advance') else d0)
        d.qpos[2]+=gap
        d.qvel[:3]=vel
        mj.mj_forward(w.model,d)
        d.qacc_warmstart[:]=0.
        check(abs(min(clearances(w,ids,d))-gap)<1.e-9 and
              np.array_equal(d.qvel[3:],d0.qvel[3:]) and np.array_equal(d.qpos[3:7],d0.qpos[3:7]),
              'isolated change')
        initial[name]=d
    initial.update(warm)
    check(tuple(initial)==PHYSICAL,'arms')
    return initial,pre

def trial(key):
    w,ids=dr.world()
    anchors={(int(r['lead']),r['arm']):r for r in read(prior.HERE/'正式/沉降回放.csv')
             if r['key']==key and r['arm'] in ('base','gap')}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    check(not j[:,:,6].any() and not dr.s.jumps(u[mt.searchsorted(hold-340*MS):mt.searchsorted(hold+410*MS)]),
          'fault or target jump')
    h=mt.searchsorted(hold)
    steady=(u[:,12:,1]==0)&(u[:,12:,3]==0)&(u[:,12:,4]==5)
    check(mt[h]==hold and not steady[h-1].all() and steady[h:].all(),'hold')
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    raw=estimated(w,z,at_joint(t,jt,j,'last'))
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    expected=np.c_[j[st,:12,0],j[st,12:,1]]
    stop=int(np.abs(t-(hold+180*MS)).argmin())
    out=defaultdict(list)
    for lead in LEADS:
        ref=anchors[lead,'base']
        ii,jj=dr.s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii]
        mid=mt.searchsorted(at,'right')
        initial,pre=history(w,ids,it[:ii+1],imu[:ii+1],jt[:jj+1],j[:jj+1],mt[:mid],u[:mid],at)
        tag=dict(key=key,session=key[0],lead=lead,seed=at,status=ref['status'])
        out['前窗'].extend({**tag,**r} for r in pre)
        post=measured(w,ids,imu[ii:ii+5],it[ii:ii+5],jt,j)
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        ix=grid.searchsorted(t,'right')-1
        check(ref['source']==src and ref['target']==target and int(ref['seed'])==at
              and (ref['status']=='aborted')==(key in ABORT),'paired tape')
        rows={}
        axes={}
        for arm,d in initial.items():
            forces=[]
            def monitor(n,state):
                if n<40:forces.append(state.qfrc_constraint[2])
                if n==39:forces.append(state.qvel[2])
            x,tau=replay(w,d,tape,monitor)
            dv=forces.pop()-d.qvel[2]
            force=np.mean(forces)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            rows[arm]=dict(**tag,arm=arm,chosen=arm,hold=hold,feedback=jt[jj],
                   history_start=it[ii-16],previous_mit=mt[mid-1],start_ns=t[0],end_ns=t[-1],
                    history=real.fingerprint(it[ii-16:ii+1],imu[ii-16:ii+1],
                           jt[jt.searchsorted(pre[3]['joint']):jj+1],j[jt.searchsorted(pre[3]['joint']):jj+1],
                           mt[mt.searchsorted(it[ii-16]-8*MS):mid],u[mt.searchsorted(it[ii-16]-8*MS):mid]),
                   target=target,source=src,trace=real.fingerprint(x,tau),
                   measured=truth[-1],sim=angles[-1],err=angles[-1]-truth[-1],abs_deg=abs(angles[-1]-truth[-1]),
                   err180=angles[stop]-truth[stop],entry_h=(sim[0,1]-raw[0,1])*sign,
                   tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                   gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth),gap=min(clearances(w,ids,d)),
                   vx=d.qvel[0],vy=d.qvel[1],vz=d.qvel[2],real_force=post['force'],real_dv=post['dv'],
                   sim_force=force,sim_dv=dv,force_err=force-post['force'],
                   last_err=force-post['prev'],dv_err=dv-post['dv'])
            if (lead,arm) in anchors:
                check(all(str(rows[arm][k])==anchors[lead,arm][k] for k in ('trace','target','source','seed',
                       'measured','sim','leg','wheel','gyro','entry_h','err','tilt','feedback','end_ns',
                       'start_ns','sim_force','sim_dv','force_err','dv_err')),'M8 anchor '+key+arm)
            axes[arm]=[dict(**tag,arm=arm,axis=name,unit='rad' if a<12 else 'rad/s',
                        rmse=rms(err[:,a]),bias=err[:,a].mean(),peak=max(abs(err[:,a]))) for a,name in enumerate(AXES)]
        votes=[(a,rows[a]['sim']) for a in PHASES]
        winner=representative(votes)
        rows['middle']=dict(rows[winner],arm='middle')
        axes['middle']=[dict(r,arm='middle') for r in axes[winner]]
        low,high=min(v for a,v in votes),max(v for a,v in votes)
        out['区间'].append(dict(**tag,measured=truth[-1],chosen=winner,low=low,high=high,
                           span=high-low,inside=int(low<=truth[-1]<=high)))
        for arm in ARMS:
            out['回放'].append(rows[arm])
            out['逐轴'].extend(axes[arm])
    check(locks==json.loads((COAST/'补充来源.json').read_text()),'changed input')
    return out

def freeze(dest):
    return dict(parent=PIN,prior=PRIOR,code=pins(),train=list(TRAIN),development=list(TEST),
                physical=list(PHYSICAL),representative='middle',primary='median',
                results={k:sha(dest/('C组'+k+'.csv')) for k in TABLES})

def run(dest):
    verify()
    dest.mkdir()
    rows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:
                check(json.loads((dest/'冻结.json').read_text())==freeze(dest),'C freeze')
            for key,data in zip(keys,pool.map(trial,keys),strict=True):
                for name,vals in data.items():rows[name].extend(vals)
                print(key,len(data['回放']),flush=True)
            if keys==TRAIN:
                for k in TABLES:save(dest/('C组'+k+'.csv'),rows[k])
                write(dest/'冻结.json',freeze(dest))
                print('frozen',sha(dest/'冻结.json'),flush=True)
    verify()
    for name in TABLES:save(dest/(name+'.csv'),rows[name])
    print('done',len(rows['回放']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
