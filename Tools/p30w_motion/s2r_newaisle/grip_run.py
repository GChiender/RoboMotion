"""Offline contact challenge, with paired snapshots and a separately closed policy loop."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_impulse import hold_run as hold
from s2r_impulse.tracks import per_axis
from s2r_driveclock import rollout as roll
from s2r_driveclock.plant import Monitor,predict,mode,sample,held,replay,STEP
from s2r_driveclock.recording import real,require,MS,order,sha,records,extract
from s2r_driveclock.metrics import output
from s2r_waitstation.sign_math import opening
from s2r_station.lateral_math import compare
from .grip import ARMS,WHEELS,FIT,configure,hit,check_bounds,select

PARENT=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_impulse'
PIN='afcc3de835ceae4c62f6cad8bc6aaa70685d45bd21e58091075d9c232fa11e67'

def verify():
    f=PARENT/'SHA256SUMS'
    require(sha(f)==PIN,'parent')
    for line in f.read_text().splitlines():
        h,name=line.split('  ',1)
        if name.endswith(('.csv','.py')) and ('/hold/' in name or 's2r_impulse/hold' in name or '/整段/' in name):
            require(sha(Path(name))==h,name)
    hold.previous()

def source(key):
    return next(r for r in real.load_rows(PARENT/'hold/正式/片段.csv') if r['clip']==key)

def measure(key,arm,section,grid,y,r,a,index,on,end):
    jt=r['send_ns']
    i=jt.searchsorted(on)-1
    jt=jt[i:jt.searchsorted(end,'right')]
    require(jt[0]<on<=jt[1] and len(jt)>=4 and (np.diff(jt)<=4*MS).all(),'joint support')
    pred=sample(grid,y,jt,STEP)
    obs=r['dq'][i:i+len(jt),:][:,index[-4:]]
    fields=dict(clip=key,arm=arm,phase=section)
    valid=jt>=on
    leg=pred[valid,10:22]-r['q'][i:i+len(jt),:][:,index[:12]][valid]
    it=r['raw_imu_send_ns']
    sel=(it>=on)&(it<=end)
    imu=r['raw_imu'][sel]
    sim=sample(grid,y,it[sel],STEP)
    tilt=roll.score.old.inclination(imu[:,6:10],sim[:,[4,5,6,3]])
    summary=dict(**fields,n=len(jt)-1,ms=(end-on)/MS,leg_rmse=real.rms(leg),calf_rmse=real.rms(leg[:,8:]),
        wheel_rmse=real.rms(pred[valid,38:]-obs[valid]),gyro_rmse=real.rms(sim[:,7:10]-imu[:,3:6]),
        tilt_rmse_deg=real.rms(tilt),body_z=float(sim[:,2].min()))
    wheels=[]
    for j,w in enumerate(WHEELS):
        v=pred[:,38+j]
        b=obs[:,j]
        def first(data):
            cross=hold.crossing(jt,data,on,int(jt[-1]))
            if cross is None:return None,0
            start=jt.searchsorted(on+round(cross[0]*MS))
            return cross[0],int(np.sign(data[start])) if hit(data[start:start+3]) else 0
        x,s=first(b)
        p,q=first(v)
        wheels.append(dict(**fields,axis=w,real_first_ms=x,sim_first_ms=p,real_sign=s,sim_sign=q,
            extra=int(x is None and p is not None),miss=int(x is not None and p is None),
            matched_ms=(p-x if s and s==q else None),real_rms=real.rms(b[1:]),sim_rms=real.rms(v[1:]),
            rmse=real.rms(v[1:]-b[1:]),peak=float(np.max(abs(v[1:]-b[1:])))))
    return wheels,summary

def run_snapshot(job):
    case,arms=job
    key,on,off,r,a,index,_,_=case
    sig=source(key)
    before=a['t'][0]
    i0=int((on-before)//STEP)
    z,state,prior=predict(key,r,a,{i0})
    require(real.fingerprint(z['history'])==sig['sim_sha'] and real.fingerprint(z['mit'])==sig['mit_sha']
            and prior==int(sig['seed_ns']) and on==int(sig['on_ns']),'snapshot')
    world=state['world']
    snap=state[i0]
    m=world.model
    geoms=hold.sim.verify_model(m,a['names'])
    g=np.r_[0,geoms]
    old=m.geom_friction[g].copy()
    cutoff=int(sig['cutoff_ns'])
    grid=before+np.arange(len(z['history']))*STEP
    clock=grid[i0:grid.searchsorted(cutoff,'right')]
    controls=held(z['tick'],z['mit'],clock,hold.LAG)
    require((controls[:,12:,4]==5).all() and not controls[:,12:,[1,3]].any(),'hold mode')
    require(real.fingerprint(snap.qpos,snap.qvel)==sig['seed_sha'],'seed')
    wheels,segments,contacts=[],[],[]
    for arm in arms:
        configure(m,geoms,arm)
        count=np.zeros(4,dtype=int)
        force=np.zeros((len(clock),4,4))
        axis_lookup={int(k):j for j,k in enumerate(geoms)}
        space=np.zeros(6)
        def monitor(i,d):
            for k,c in enumerate(d.contact):
                left,right=c.geom
                require(left==0 and right in axis_lookup and c.dim==(6 if arm else 3),'ground contact')
                if arm:
                    require(c.friction[0]==c.friction[1]==.7 and abs(c.friction[2]-1e-5)<1e-12 and
                            np.max(abs(c.friction[3:]-arm/1000))<1e-12,'runtime friction')
                j=axis_lookup[right]
                count[j]+=1
                mj.mj_contactForce(m,d,k,space)
                moment=float(np.linalg.norm(space[4:]))
                check_bounds(space[0],moment,arm)
                force[i,j]+=space[0],moment,abs(space[3]),np.linalg.norm(space[1:3])
        try:
            y,_=replay(world,snap,controls,monitor=monitor)
        finally:
            m.geom_condim[0]=3
            m.geom_friction[g]=old
        require((count>0).all(),'each wheel contacted floor')
        if not arm:np.testing.assert_array_equal(y,z['history'][i0:i0+len(y)])
        # Only the joint immediately before the pulse needs pre-fork state.
        hist=np.vstack([z['history'][i0-10:i0],y])
        ext=grid[i0-10:i0+len(clock)]
        rows,summary=measure(key,arm,'fixed',ext,hist,r,a,index,on,cutoff)
        wheels.extend(rows)
        segments.append(summary)
        for j,w in enumerate(WHEELS):
            contacts.append(dict(clip=key,arm=arm,axis=w,n=len(y),contacts=int(count[j]),normal_N=float(force[:,j,0].mean()),
                roll_Nm=float(force[:,j,1].mean()),twist_Nm=float(force[:,j,2].mean()),tangent_N=float(force[:,j,3].mean()),
                roll_bound_ratio=float(np.sum(force[:,j,1])/(arm*.001*np.sum(force[:,j,0]))) if arm else None,
                tape=real.fingerprint(controls),start=sig['seed_sha'],state=real.fingerprint(y)))
    print('fixed',key,len(segments),flush=True)
    return wheels,segments,contacts

def flatten(results):
    return [sum((r[j] for r in results),[]) for j in range(len(results[0]))]

def fit(pool,cases):
    require(tuple(c[0] for c in cases)==FIT,'calibration only')
    scores=flatten(list(pool.map(run_snapshot,[(c,(0.,.01,*ARMS)) for c in cases])))
    best=select([r for r in scores[0] if r['arm'] in ARMS])
    print('selected',best,[(x['clip'],x['arm'],round(x['wheel_rmse'],5)) for x in scores[1]],flush=True)
    return best,scores

def start_events(clip,arm,on,off,r,index,grid,z):
    jt=r['send_ns']
    valid=(jt>=on-80*MS)&(jt<=off)
    t=jt[valid]
    obs=r['dq'][valid][:,index[-4:]]
    pred=sample(grid,z['history'][:,38:],t,STEP)
    mt=r['raw_target_send_ns']
    subset=(mt>=on-80*MS)&(mt<=off+80*MS)
    u=mt[subset]
    old=r['raw_target'][subset][:,index[-4:],4]
    new=sample(z['tick'],z['mit'][:,12:,4],u,10*MS)
    def bracket(y):
        try:return mode(u,y,on,off,4*MS)
        except ValueError:return None
    b1,b2=bracket(old),bracket(new)
    def phase(e,b):
        if b is None or e['status']!='observed':return 'unknown'
        return 'hold' if e['confirm_ns']<=b[0] else 'drive' if e['previous_ns']>=b[1] else 'transition'
    events=[]
    for j,w in enumerate(WHEELS):
        a=opening(t,obs[:,j],on,off)
        b=opening(t,pred[:,j],on,off)
        lo,hi,delta,status=compare(a,b)
        s=phase(a,b1)
        p=phase(b,b2)
        matched=s in ('hold','drive') and s==p and a.get('direction')==b.get('direction')!=0
        events.append(dict(clip=clip,arm=arm,axis=w,real_status=a['status'],sim_status=b['status'],
           real_ms=a.get('hi_ms'),sim_ms=b.get('hi_ms'),real_dir=a.get('direction'),sim_dir=b.get('direction'),
           real_phase=s,sim_phase=p,lo=lo,hi=hi,diff_ms=delta,compatible=int(matched),
           screen=status if matched else 'unmatched',real_drive_ms=(b1[1]-on)/MS if b1 else None,
           sim_drive_ms=(b2[1]-on)/MS if b2 else None))
    return events,b2


def free(job):
    case,arm=job
    if case is None:
        key='D1'
        r,a,_=roll.ref.source('D12')
        parts=[('D'+v['pulse'],int(v['start_ns']),int(v['stop_ns'])) for v in real.load_rows(roll.lat.INDEX/'脉冲.csv')
               if v['clip']=='D' and int(v['pulse']) in (7,8,9,10)]
    else:
        key,on,off,r,a,_,_,_=case
        parts=[(key,on,off)]
    index=order(r['joint_names'],a['names'])
    native=Monitor.setup
    def setup(self,runner,*args):
        v=native(self,runner,*args)
        m=runner.world.model
        ids=hold.sim.verify_model(m,a['names'])
        configure(m,ids,arm)
        return v
    with patch.object(Monitor,'setup',setup):
        z,_,previous=predict(key,r,a,set())
    grid=a['t'][0]+np.arange(len(z['history']))*STEP
    trajectories=[]
    axes=[]
    wheels=[]
    segments=[]
    events=[]
    for clip,on,off in parts:
        row=roll.evaluate(clip,0,r,a,z,previous,0,on,off)
        if arm==0:
            ref,=[old for old in real.load_rows(PARENT/'main/整段/自由仿真.csv')
                if old['clip']==clip and old['lag']==old['tau']=='0']
            require(all(str(v)==ref[k] for k,v in row.items()),'baseline drift')
        trajectories.append(dict(arm=arm,**row))
        axes.extend(dict(arm=arm,**q) for q in per_axis(clip,0,0,r,a,z,on,off))
        e,b=start_events(clip,arm,on,off,r,index,grid,z)
        events.extend(e)
        if case is not None:
            cutoff=int(source(key)['cutoff_ns'])
            require(b is not None and b[0]>=cutoff,(clip,arm,b,cutoff,'switched early'))
            w,s=measure(key,arm,'free',grid,z['history'],r,a,index,on,cutoff)
            wheels.extend(w)
            segments.append(s)
    print('free',key,arm,len(axes),flush=True)
    return wheels,segments,trajectories,axes,events

def main(dest):
    verify()
    raw,hashes=records()
    cases=[extract(*j) for j in raw]
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        best,calibration=fit(pool,cases[:2])
        output(dest,'选择',calibration[0])
        receipt=dict(parent=PIN,source=hashes,fit=FIT,grid=ARMS,choice_mm=best,urdf=hold.src.SHA,
            choice_sha=sha(dest/'选择.csv'),mujoco=mj.__version__,numpy=np.__version__,
            hardware=False,production=False,independent=False)
        with (dest/'冻结.json').open('x') as f:print(json.dumps(receipt,ensure_ascii=False,indent=2),file=f)
        trials=(0.,.01,best)
        transfer=flatten(list(pool.map(run_snapshot,[(c,trials) for c in cases[2:]])))
        fixed=[x+y for x,y in zip(calibration,transfer)]
        output(dest,'接触',fixed[2])
        runs=flatten(list(pool.map(free,[(c,a) for c in [None]+cases for a in trials])))
    starts=fixed[0]+runs[0]
    summaries=fixed[1]+runs[1]
    require(len(runs[2])==36 and len(runs[3])==576 and len(runs[4])==144 and len(starts)==232,'coverage')
    for name,rows in [('检验',starts),('保持',summaries),('自由',runs[2]),('逐轴',runs[3]),('初动',runs[4])]:
        output(dest,name,rows)

if __name__=='__main__':main(Path(sys.argv[1]))
