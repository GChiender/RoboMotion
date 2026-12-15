"""Matched short rollouts over C. Reads existing recordings and frozen SR9 only."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import os,sys
import numpy as np
import mujoco
from s2r_rebound.real_source import rec,plant
from s2r_rebound.real_run import digest
from s2r_obstruction.motion_run import dr,AXES,vertical
from s2r_wheelhold.mitplant_run import replay
from s2r_coast.load_contact import normals
from s2r_mapshift.source import read,put,sha
from s2r_obstruction.review import dump
from .plant_math import need,seeds,shifted,sample,arm_tape,directional,STEP,WINDOW,MS,ARMS

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_hipphase/plant'
OLD=ROOT/'unit_tests/task_p30w_s2r_rebound/real/正式/事件.csv'
PURE=('左横移_003','左横移_005','右横移_001','右横移_002')
LEGS=('FL','FR','RL','RR')
PERIODS=(40,120)
ALL=(*ARMS,'continuous')
PHASES=('early','middle','late')

def rms(v):
    return float(np.sqrt(np.mean(v*v)))

def compare(key,jt,j,it,imu,g,x):
    rows=[]
    for ms in PERIODS:
        b=key['b_ns']
        ji,jk=sample(jt,b,b+ms*MS,g)
        ii,ik=sample(it,b,b+ms*MS,g)
        need(len(ji)>=ms//4 and len(ii)>=ms//10,'count')
        q=x[jk,10:22]-j[ji,:12,0]
        wheel=x[jk,38:42]-j[ji,12:,1]
        gyro=x[ik,7:10]-imu[ii,3:6]
        tilt=np.degrees(np.arccos(np.clip(np.sum(vertical(x[ik][:,[4,5,6,3]])*
                                      vertical(imu[ii,6:10]),1),-1,1)))
        row=dict(**key,ms=ms,j_n=len(ji),i_n=len(ii),hip=rms(q[:,:4]),leg8=rms(q[:,4:]),
                 wheel=rms(wheel),gyro=rms(gyro),tilt=rms(tilt),worst=max(map(rms,q[:,:4].T)))
        for name,data in [('hip',q[:,:4]),('thigh',q[:,4:8]),('calf',q[:,8:]),
                          ('speed',wheel),('gyro',gyro)]:
            labels='xyz' if name=='gyro' else LEGS
            for side,v in zip(labels,data.T,strict=True):
                row[name+'_'+side]=rms(v)
                row[name+'_bias_'+side]=float(np.mean(v))
        rows.append(row)
    return rows

def run(clip,offset=0):
    k,on,off,r,a,perm,gaps,_=clip
    ref=next(x for x in read(OLD) if x['clip']==k)
    need((on,off)==(int(ref['on']),int(ref['off'])) and tuple(a['names'])==AXES,'clip')
    z,state,prior=plant.predict(k,r,a,set())
    need(digest(z['history'],z['mit'])==ref['forecast'],'SR9 trajectory')
    st,s=z['tick'],z['mit']
    w=state['world']
    m=w.model
    ids=rec.sim.verify_model(m,AXES)
    need(np.all(m.geom_friction[ids,0]==.7) and m.opt.timestep==.0005,'plant')
    mapping={int(gid):i for i,gid in enumerate(ids)}
    it,imu=r['raw_imu_send_ns'],r['raw_imu']
    jt,j=r['send_ns'],r['state'][:,perm]
    tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
    need(not j[:,:,6].any() and np.isfinite(j).all() and np.isfinite(imu).all(),'input')
    grid=a['t'][0]+np.arange(len(z['history']))*STEP
    starts=(shifted if offset else seeds)(it,jt,tx,on,off)
    rows=[]
    traces=[]
    for n,b,t in starts:
        clock=b+np.arange(WINDOW//STEP)*STEP
        data=j[jt.searchsorted(t)]
        q,v=data[:,0],data[:,1]
        im=imu[it.searchsorted(b)]
        key=dict(clip=k,kind=ref['kind'],phase=PHASES[3*(n-on)//(off-on)],
                 nominal_ms=(n-on)//MS,b_ns=b,j_ns=t)
        rows.extend(compare(dict(**key,arm='continuous'),jt,j,it,imu,grid,z['history']))
        main,spread=dr.s.initialize(w,ids,im,q,v,1)
        for arm in ARMS:
            command=arm_tape(arm,b,clock,tx,u,st,s)
            d=main
            if arm in ('zero','deep','advance'):
                p=q+v*((b-t)*1.e-9) if arm=='advance' else q
                d,_=dr.s.initialize(w,ids,im,p,v,{'zero':0,'deep':3,'advance':1}[arm])
            mu={'mu55':.55,'mu85':.85}.get(arm,.7)
            loads=np.empty((len(clock),4))
            def contact(i,step):
                loads[i]=normals(m,step,mapping)
                need(abs(loads[i].sum()-step.qfrc_constraint[2])<1e-5,'unexpected support')
                for c in step.contact:
                    if 0 in c.geom:need(abs(c.friction[0]-mu)<1e-8,'wheel friction')
            try:
                m.geom_friction[ids,0]=mu
                x,tau=replay(w,d,command,contact)
            finally:
                m.geom_friction[ids,0]=.7
            h=dict(**key,arm=arm)
            np.testing.assert_array_equal(x[0,10:26],d.qpos[w.qi])
            if arm=='record':
                original=digest(command)
            elif arm in ('zero','deep','advance','mu55','mu85'):
                need(digest(command)==original,'tapes differ')
            if arm=='hips':
                np.testing.assert_array_equal(command[:,4:],arm_tape('record',b,clock,tx,u,st,s)[:,4:])
            rows.extend(compare(h,jt,j,it,imu,clock,x))
            traces.append(dict(**h,mu=mu,main_spread_mm=spread,vx=d.qvel[0],vy=d.qvel[1],
                     vz=d.qvel[2],z=d.qpos[2],peak_hip_tau=abs(tau[:,:4]).max(),
                     **{'load_'+ax:mean for ax,mean in zip(LEGS,loads.mean(0))},
                     support_N=loads.sum(1).mean(),contacts=np.mean((loads>0).sum(1)),
                     initial=digest(d.qpos,d.qvel,d.qacc_warmstart),
                     tape=digest(clock,command),trace=digest(x,tau,loads)))
    print(k,len(starts),len(traces),flush=True)
    return rows,traces,dict(clip=k,on=on,off=off,prior=prior,gaps_ms=gaps,n=len(starts),sr9=ref['forecast'])

def main():
    dest=Path(sys.argv[1]).resolve()
    need(dest.parent==HERE and not dest.exists(),'use a new local path')
    need(Path(os.environ['TMPDIR']).resolve()==HERE,'TMPDIR')
    jobs,files=rec.records()
    clips=[rec.extract(*j) for j in jobs]
    need(len(clips)==8 and {c[0] for c in clips}==set(rec.NAMES),'coverage')
    from .plant_stats import report
    with ProcessPoolExecutor(5,mp_context=get_context('fork')) as pool:
        result=list(pool.map(run,clips))
        extra=list(pool.map(run,clips,[100]*len(clips)))
    rows=[r for group,_,_ in result for r in group]
    traces=[r for _,group,_ in result for r in group]
    need(len(rows)==150*len(PERIODS)*len(ALL) and len(traces)==150*len(ARMS),'counts')
    with TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'final'
        p.mkdir()
        dump(p/'逐窗.csv',rows)
        dump(p/'轨迹.csv',traces)
        put(p/'来源.json',dict(files=files,clips=[c for _,_,c in result],axes=AXES,
            sr9_csv=sha(OLD),mujoco=mujoco.__version__,numpy=np.__version__,
            code={f.name:sha(f) for f in [HERE/'plan.md',HERE/'phase.md',*sorted(Path(__file__).parent.glob('plant*.py'))]}))
        report(p,rows,PURE,ALL,PERIODS,LEGS,PHASES)
        check=Path(tmp)/'shifted'
        check.mkdir()
        other=[r for group,_,_ in extra for r in group]
        aux=[r for _,group,_ in extra for r in group]
        count=sum(c['n'] for _,_,c in extra)
        need(len(other)==count*len(PERIODS)*len(ALL) and len(aux)==count*len(ARMS),'shifted counts')
        dump(check/'逐窗.csv',other)
        dump(check/'轨迹.csv',aux)
        report(check,other,PURE,ALL,PERIODS,LEGS,PHASES)
        for f in check.iterdir():f.rename(p/('错相'+f.name))
        p.rename(dest)

if __name__=='__main__':main()
