"""Historical SR9 MIT replay, no measured feedback after a single causal seed."""
from pathlib import Path
import json
import sys
from statistics import mean
import numpy as np
import mujoco as mj
from s2r_isolation import state_run as ref
from s2r_isolation.factor import HERE as PREV,require,read,save,sha
from s2r_isolation.state_run import (initialize,coast,coast_source,base,NAMES,AXES,MS,STEP,LAG,
        real,sample,held,replay,vertical,COAST)
from s2r_sweep.clock_math import jumps
from .settle import GRID,TRAIN,TEST,ABORT,BASE,locate,choose,summarize
HERE=PREV.parent.parent/'task_p30w_s2r_split/settle'
PIN='ef13c9a7807aefbbbe19ed12a47eaaa03c7c245455b91da648f7fd8f65bd33ad'


def verify():
    manifest=PREV.parent/'SHA256SUMS'
    require(sha(manifest)==PIN and sha(ref.URDF)==ref.SHA,'locked sources')
    index={str(real.ROOT/name):h for h,name in (s.split('  ',1) for s in manifest.read_text().splitlines())}
    sources=[Path(ref.__file__),Path(coast.__file__),Path(coast_source.__file__),
             PREV/'起点/回放.csv',COAST/'动作.csv',COAST/'自动.csv',COAST/'补充来源.json']
    for f in sources:require(index[str(f)]==sha(f),f.name)
    src={p.name:sha(p) for p in (HERE/'plan.md',Path(__file__).with_name('settle.py'),Path(__file__))}
    for line in (HERE/'预设.sha256').read_text().splitlines():
        h,name=line.split('  ')
        require(src[Path(name).name]==h,'plan changed')
    return dict(previous=PIN,urdf=ref.SHA,code=src,files={p.name:sha(p) for p in sources},
                mujoco=mj.__version__,numpy=np.__version__)


def world():
    # Use a C template, with fresh MjData for every trial. The predictions are discarded.
    r,a=ref.source('C184')
    _,rec,_=ref.predict('C184',r,dict(a,t=a['t'][:2]),{0})
    w=rec['world']
    require(w.model.opt.timestep==.0005 and STEP==500000 and tuple(a['names'])==AXES,'SR9')
    require(np.array_equal(LAG,np.repeat([4*MS,0],[4,12])),'schedule')
    require([w.model.joint(k).qposadr[0] for k in AXES]==list(w.qi) and
            [w.model.joint(k).dofadr[0] for k in AXES]==list(w.vi) and
            [w.model.actuator('motor_'+k).id for k in AXES]==list(w.ai),'axis order')
    return w,ref.verify_model(w.model,AXES)


def force_trace(w,ids,d,tape):
    # Euler contacts and constraint force at solver time t, before advancing to t + 0.5 ms.
    m=w.model
    require(m.opt.integrator==0 and m.geom_type[0]==mj.mjtGeom.mjGEOM_PLANE,'contact convention')
    lut={int(k):n for n,k in enumerate(ids)}
    trace=np.zeros((len(tape),5))
    net=np.empty(len(tape))
    tmp=np.zeros(6)
    def observe(i,state):
        for j,c in enumerate(state.contact):
            a,b=c.geom
            if c.efc_address<0 or (a!=0 and b!=0):continue
            mj.mj_contactForce(m,state,j,tmp)
            trace[i,lut.get(b if a==0 else a,4)]+=(1 if a==0 else -1)*(tmp[:3]@c.frame.reshape(3,3)[:,2])
        net[i]=state.qfrc_constraint[2]
    x,u=replay(w,d,tape,observe)
    diff=np.max(abs(trace.sum(axis=1)-net))
    require(trace.min()>-1e-8 and diff<1e-7,'vertical force accounting')
    return x,u,trace,diff


def contact(tag,f,grid,hold):
    for lo,hi in [(-40,0),(0,100),(100,200),(200,300),(300,400)]:
        if lo<0 and not tag['lead']:continue
        g=f[(grid>=hold+lo*MS)&(grid<hold+hi*MS)]
        require(len(g)==(hi-lo)*MS//STEP,'load coverage')
        support=g[:,:4]>=10.
        rear=g[:,2]+g[:,3]
        avg=g[:,:4].mean(axis=0)
        yield dict(**tag,lo_ms=lo,hi_ms=hi,n=len(g),FL=avg[0],FR=avg[1],RL=avg[2],RR=avg[3],
                   peak_N=g[:,:4].max(),other_peak_N=g[:,4].max(),rear_N=rear.mean(),
                   rear_low_ms=(~support[:,2:]).all(axis=1).sum()*.5,
                   four_ms=support.all(axis=1).sum()*.5,no_support_ms=(~support).all(axis=1).sum()*.5)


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
    require(mt[q]==hold and not mask[q-1].all() and mask[q:].all(),'holding')
    require(not j[:,:,6].any() and not jumps(u[mt.searchsorted(hold-420*MS):mt.searchsorted(t[-1])+1]),'telemetry')
    require(key in TRAIN+TEST and key[0]==row['session'] and (status=='aborted')==(key in ABORT),'trial status')
    for lead in GRID:
        ii,jj=locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii]
        gaps={}
        for name,seq,limit in [('imu',it,10),('joint',jt,4),('mit',mt,4)]:
            lo,hi=seq.searchsorted([at-4*MS,t[-1]])
            require(0<lo<hi<len(seq),'bounded clock')
            dt=np.diff(seq[lo-1:hi+1])
            require(0<dt.min() and dt.max()<=limit*MS,'gap')
            gaps[name+'_max_ns']=dt.max()
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        d,gap=initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
        require(not d.qvel[:3].any(),'unobserved translation')
        x,tau,f,diff=force_trace(w,ids,d,tape)
        view=sample(grid,x,t,STEP)
        virtual=np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]]
        angles=coast.angles(t,virtual)
        tilt=np.degrees(np.arccos(np.clip((vertical(virtual[:,6:])*vertical(z[:,6:])).sum(axis=1),-1,1)))
        axes=sample(grid,x,times,STEP)
        err=np.c_[axes[:,10:22],axes[:,38:42]]-v
        tag=dict(key=key,session=key[0],lead=lead,status=status)
        rms=real.rms
        sim=sign*angles[-1,0]
        gyro=view[:,7:10]-z[:,3:6]
        loads=list(contact(tag,f,grid,hold))
        score=dict(**tag,sign=sign,peak=float(row['peak']),trial=row['trial'],seed=at,feedback=jt[jj],hold=hold,
                   lag_imu_ms=(hold-lead*MS-at)/MS,lag_state_ms=(at-jt[jj])/MS,offset_ms=(t[0]-hold)/MS,
                   span_ms=(t[-1]-t[0])/MS,grid_lag_ns=max(((t-at)%STEP).max(),((times-at)%STEP).max()),
                   start_z=d.qpos[2],gap_mm=gap,start_ns=t[0],end_ns=t[-1],count=len(t),feedback_count=len(times),
                   target=real.fingerprint(grid,tape),trace=real.fingerprint(x,tau),
                   source=real.fingerprint(it[ii: l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop]),
                   measured=expected,sim=sim,err=sim-expected,abs_deg=abs(sim-expected),true_yaw=truth[-1,1]*sign,
                   predicted_yaw=angles[-1,1]*sign,sign_match=int(np.sign(expected)==np.sign(sim)),
                   yaw_rms=rms(truth[:,1]-angles[:,1]),tilt=rms(tilt),peak_tilt=max(tilt),
                   leg=rms(err[:,:12]),wheel=rms(err[:,12:]),gyro=rms(gyro),
                   gx=rms(gyro[:,0]),gy=rms(gyro[:,1]),gz=rms(gyro[:,2]),
                   force_residual_N=diff,rear_low_ms=sum(v['rear_low_ms'] for v in loads if v['lo_ms']>=0),
                   early_four_ms=loads[-4]['four_ms'],late_four_ms=loads[-1]['four_ms'],**gaps)
        if lead in (0,120):
            refrow=anchors[key,lead]
            require(all(str(score[k])==refrow[k] for k in ('target','trace','seed','feedback','start_ns','end_ns',
                         'abs_deg','tilt','gyro','leg','wheel','sim','measured')),'old anchor '+key+' '+str(lead))
        details=[dict(**tag,axis=k,unit='rad' if n<12 else 'rad/s',rmse=rms(err[:,n]),
                      bias=err[:,n].mean(),peak=np.max(abs(err[:,n]))) for n,k in enumerate(AXES)]
        curve=[dict(**tag,stamp=stamp,ms=(stamp-hold)/MS,measured=sign*truth[n,0],sim=sign*angles[n,0],
                    tilt=tilt[n],real_wz=z[n,5],sim_wz=view[n,9]) for n,stamp in enumerate(t)]
        yield score,details,curve,loads


def write(f,obj):
    with f.open('x') as h:json.dump(obj,h,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)


def run(dest):
    dest.mkdir(parents=True,exist_ok=False)
    provenance=verify()
    records=[r for r in read(COAST/'动作.csv') if r['grade']=='全段']
    require(len(records)==13 and {r['key'] for r in records}==set(TRAIN+TEST),'complete pulses')
    locks=json.loads((COAST/'补充来源.json').read_text())
    prior=locks.copy()
    trial={r['trial']:r['status'] for r in read(COAST/'自动.csv')}
    anchors={(r['key'],int(r['lead'])):r for r in read(PREV/'起点/回放.csv') if r['model']=='0'}
    w,ids=world()
    scratch={'回放':[],'关节':[],'转角':[],'轮载':[]}
    for keys in (TRAIN,TEST):
        for key in keys:
            row,=[r for r in records if r['key']==key]
            status=trial.get(row['trial'],'manual_label' if row['trial'] else 'unlabeled')
            for run_rows in evaluate(w,ids,row,locks,status,anchors):
                for n,val in zip(scratch,run_rows,strict=True):
                    scratch[n].extend([val] if n=='回放' else val)
            print('replayed',key,flush=True)
        if keys==TRAIN:
            rows=scratch['回放']
            choice,table=choose(rows)
            save(dest/'选型.csv',rows)
            save(dest/'排序.csv',table)
            sensitivity=[]
            for omitted in [*( (k,) for k in TRAIN),ABORT]:
                pick,stats=choose([r for r in rows if r['key'] not in omitted],omitted)
                sensitivity.extend(dict(omit='/'.join(omitted),chosen=int(x['lead']==pick),**x) for x in stats)
            save(dest/'敏感性.csv',sensitivity)
            write(dest/'冻结.json',dict(choice=choice,cohort=TRAIN,grid=GRID,
                sha256=sha(dest/'选型.csv'),ranking=sha(dest/'排序.csv'),**provenance))
            print('frozen',choice,flush=True)
    require(prior==locks and len(scratch['回放'])==104,'sources')
    table+=summarize([r for r in scratch['回放'] if r['session']=='D'],TEST)
    for name,rows in scratch.items():save(dest/(name+'.csv'),rows)
    save(dest/'合计.csv',table)
    from .settle_report import report
    report(dest)
if __name__=='__main__':run(Path(sys.argv[1]))
