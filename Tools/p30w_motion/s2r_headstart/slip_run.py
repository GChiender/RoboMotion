"""Matched historical windows. Only the seed translation differs across conditions."""
from copy import copy
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from s2r_split import settle_run as old
from s2r_split.settle_run import (read,save,sha,require,world,write,PREV,COAST,
    coast_source,coast,base,NAMES,AXES,MS,STEP,LAG,real,sample,held,vertical,
    initialize,locate,jumps)
from .slip_contact import hypotheses,trace,windows
from .slip import TRAIN,TEST,ABORT,MODES,choose,table
HERE=old.HERE.parent.parent/'task_p30w_s2r_headstart/slip'
PIN='e707942e7abcb905d2ee89d1db466a9cdc2c1aebcc41707ae0b02f0976472789'
SET='0fa8cb93aa89ee1e9bfa6e94a0d59cb3b66616a656d7f6d4a89a341d54c24906'
LEAD=120


def verify():
    f=old.HERE/'SHA256SUMS'
    require(sha(f)==SET and sha(f.parent.parent/'SHA256SUMS')==PIN,'provenance')
    for line in f.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(real.ROOT/p)==h,p)
    code={x.name:sha(x) for x in [HERE/'plan.md',Path(__file__),Path(__file__).with_name('slip.py'),
                                 Path(__file__).with_name('slip_contact.py')]}
    for line in (HERE/'预设.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        require(code[Path(name).name]==h,'preset')
    return dict(code=code,prior=old.verify(),parent=PIN,settle=SET)


def evaluate(w,ids,row,locks,status,anchors):
    key=row['key']
    hold=int(row['hold'])
    sign=int(row['sign'])
    data,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    require(not any(x['unequal'] for x in mirror),'mismatched duplicate')
    jt,j,_=data['state']
    it,imu,_=data['imu']
    mt,u,_=data['target']
    p=base.order(NAMES,AXES)
    j=j[:,p]
    u=u[:,p]
    # A single past pair at the locked lead. No later telemetry enters hypotheses().
    ii,jj=locate(it,jt,hold,LEAD*MS,10*MS,4*MS)
    at=it[ii]
    d,gap=initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
    solutions,info,diag,per_wheel=hypotheses(w,ids,d)
    require(tuple(solutions)==MODES and (key in ABORT)==(status=='aborted') and
            abs(diag['height_mm']-gap)<1.e-9,'roster')
    common=dict(key=key,session=key[0],status=status)
    fixed=dict(**common,**diag,seed=at,feedback=jt[jj],hold=hold,
               snapshot=real.fingerprint(imu[ii],j[jj]),lead=LEAD,lag_imu_ms=(hold-LEAD*MS-at)/MS,
               lag_state_ms=(at-jt[jj])/MS)
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)
    expected=truth[-1,0]*sign
    require(abs(expected-float(row['mit_400']))<1e-6 and abs(truth[-1,1]*sign-float(row['projected_yaw']))<1e-5,'anchor')
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    v=np.c_[j[st,:12,0],j[st,12:,1]]
    q=mt.searchsorted(hold)
    mask=(u[:,12:,1]==0)&(u[:,12:,3]==0)&(u[:,12:,4]==5)
    require(mt[q]==hold and not mask[q-1].all() and mask[q:].all(),'hold')
    require(not j[:,:,6].any() and not jumps(u[mt.searchsorted(at-10*MS):mt.searchsorted(t[-1])+1]),'state')
    gaps={}
    for name,seq,limit in [('imu',it,10),('joint',jt,4),('mit',mt,4)]:
        lo,hi=seq.searchsorted([at-4*MS,t[-1]])
        require(0<lo<hi<len(seq),'clock boundary')
        dt=np.diff(seq[lo-1:hi+1])
        require(0<dt.min() and dt.max()<=limit*MS,'gap')
        gaps[name+'_max_ns']=dt.max()
    grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
    tape=held(mt,u[:,:,:6],grid,LAG)
    data_hash=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
    require(anchors[key,'zero']['source']==data_hash,'measured alignment')
    out={'回放':[],'初速度':[],'轮端':[dict(**common,**x) for x in per_wheel],
         '关节':[],'转角':[],'接触':[]}
    for mode,velocity in solutions.items():
        tag=dict(**common,mode=mode)
        origin=copy(d)
        origin.qvel[:3]=velocity
        mj.mj_forward(w.model,origin)
        origin.qacc_warmstart[:]=0
        require(np.array_equal(origin.qpos,d.qpos) and np.array_equal(origin.qvel[3:],d.qvel[3:]),'initial state')
        out['初速度'].append(dict(**fixed,mode=mode,**info[mode]))
        x,tau,contacts,vel_err,load_err=trace(w,ids,origin,tape)
        view=sample(grid,x,t,STEP)
        virtual=np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]]
        angles=coast.angles(t,virtual)
        tilt=np.degrees(np.arccos(np.clip((vertical(virtual[:,6:])*vertical(z[:,6:])).sum(axis=1),-1,1)))
        axes=sample(grid,x,times,STEP)
        err=np.c_[axes[:,10:22],axes[:,38:42]]-v
        rms=real.rms
        sim=sign*angles[-1,0]
        gyro=view[:,7:10]-z[:,3:6]
        score=dict(**tag,sign=sign,peak=float(row['peak']),trial=row['trial'],seed=at,feedback=jt[jj],hold=hold,
                   lag_imu_ms=fixed['lag_imu_ms'],lag_state_ms=fixed['lag_state_ms'],offset_ms=(t[0]-hold)/MS,
                   span_ms=(t[-1]-t[0])/MS,grid_lag_ns=max(((t-at)%STEP).max(),((times-at)%STEP).max()),
                   start_z=d.qpos[2],gap_mm=gap,start_ns=t[0],end_ns=t[-1],count=len(t),feedback_count=len(times),
                   target=real.fingerprint(grid,tape),trace=real.fingerprint(x,tau),source=data_hash,
                   measured=expected,sim=sim,err=sim-expected,abs_deg=abs(sim-expected),true_yaw=truth[-1,1]*sign,
                   predicted_yaw=angles[-1,1]*sign,sign_match=int(np.sign(expected)==np.sign(sim)),
                   yaw_rms=rms(truth[:,1]-angles[:,1]),tilt=rms(tilt),peak_tilt=max(tilt),
                   leg=rms(err[:,:12]),wheel=rms(err[:,12:]),gyro=rms(gyro),
                   gx=rms(gyro[:,0]),gy=rms(gyro[:,1]),gz=rms(gyro[:,2]),
                   velocity_residual=vel_err,force_residual_N=load_err,**gaps)
        if mode in ('zero','legacy'):
            saved=anchors[key,mode]
            require(all(str(score[k])==saved[k] for k in ('target','trace','seed','feedback','start_ns','end_ns',
                        'abs_deg','tilt','gyro','leg','wheel','sim','measured')),'past '+key+' '+mode)
        out['回放'].append(score)
        out['接触'].extend(windows(tag,contacts,grid,hold))
        out['关节'].extend(dict(**tag,axis=k,unit='rad' if n<12 else 'rad/s',rmse=rms(err[:,n]),
                   bias=err[:,n].mean(),peak=np.max(abs(err[:,n]))) for n,k in enumerate(AXES))
        out['转角'].extend(dict(**tag,stamp=stamp,ms=(stamp-hold)/MS,measured=sign*truth[n,0],sim=sign*angles[n,0],
                   tilt=tilt[n],real_wz=z[n,5],sim_wz=view[n,9]) for n,stamp in enumerate(t))
    return out


def run(dest):
    dest.mkdir(parents=True,exist_ok=False)
    provenance=verify()
    records=[r for r in read(COAST/'动作.csv') if r['grade']=='全段']
    require(len(records)==13 and {r['key'] for r in records}==set(TRAIN+TEST),'complete pulses')
    locks=json.loads((COAST/'补充来源.json').read_text())
    prior=locks.copy()
    trial={r['trial']:r['status'] for r in read(COAST/'自动.csv')}
    anchors={(r['key'],'zero'):r for r in read(old.HERE/'正式/回放.csv') if r['lead']=='120'}
    anchors.update({(r['key'],'legacy'):r for r in read(PREV/'起点/回放.csv') if r['lead']=='120' and r['model']=='1'})
    require(len(anchors)==26,'baselines')
    w,ids=world()
    scratch={}
    for keys in (TRAIN,TEST):
        for key in keys:
            row,=[r for r in records if r['key']==key]
            status=trial.get(row['trial'],'manual_label' if row['trial'] else 'unlabeled')
            for name,group in evaluate(w,ids,row,locks,status,anchors).items():
                scratch.setdefault(name,[]).extend(group)
            print('replayed',key,flush=True)
        if keys==TRAIN:
            rows=scratch['回放']
            choice,summary=choose(rows)
            save(dest/'选型.csv',rows)
            save(dest/'排序.csv',summary)
            sensitivity=[]
            for omitted in [*((k,) for k in TRAIN),ABORT]:
                pick,stats=choose([r for r in rows if r['key'] not in omitted],omitted)
                sensitivity.extend(dict(omit='/'.join(omitted),chosen=int(x['mode']==pick),**x) for x in stats)
            save(dest/'敏感性.csv',sensitivity)
            write(dest/'冻结.json',dict(choice=choice,cohort=TRAIN,grid=MODES,lead=LEAD,
                sha256=sha(dest/'选型.csv'),ranking=sha(dest/'排序.csv'),**provenance))
            print('frozen',choice,flush=True)
    require(prior==locks and len(scratch['回放'])==78,'sources')
    summary+=table([r for r in scratch['回放'] if r['session']=='D'],TEST)
    for name,rows in scratch.items():save(dest/(name+'.csv'),rows)
    save(dest/'合计.csv',summary)
    from .slip_report import report
    report(dest)
if __name__=='__main__':run(Path(sys.argv[1]))
