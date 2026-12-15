"""Measure synchronized multi-axis events and diagnose autonomous cycle timing on recorded C."""
from pathlib import Path
from itertools import zip_longest
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys,os,json
import numpy as np
import mujoco
import joint_response as jr
from s2r_clock.edge import STATE,TARGET,eligible,table,write
from s2r_hipphase.plant_run import dr,AXES,PURE,rec,plant,replay,OLD,STEP,digest
from s2r_hipphase.plant_math import arm_tape
from s2r_hipphase.source import HERE as BEFORE,sha,read
from s2r_hipphase.gait_math import modes,rises,pairs,grid
from s2r_hipphase.score import slots
from s2r_transfer.sessions import URDF,SHA
from .phase_math import MS,transition,first,compare,frozen,relative,decision

ROOT=BEFORE.parents[1]/'task_p30w_s2r_wheelphase/phase'
PIN='df6778e240f4b5fa5b17ba48eeea8dcfbe0ccdf19cbe06cbfb4ca89e42943a77'
LABELS=('qdiag','ufront','thigh','calf','wheel','speed')
def gather(rows,key,mt,m,jt,s,idx,r,world,ids):
    stamp=mt[idx]
    changed=np.any(m[1:,:,:6]!=m[:-1,:,:6],axis=2)
    changes=np.vstack((np.zeros((1,16),bool),changed))
    quiet,alone=eligible(mt,changes)
    assert changes[idx].all()
    evt={'changes':[dict(joint=n,field=TARGET[int(np.flatnonzero(m[idx,j,:6]!=m[idx-1,j,:6])[0])],
                         send_ns=int(stamp)) for j,n in enumerate(AXES)]}
    w=dict(joint_names=AXES,state_fields=STATE,target_fields=TARGET,state=s,target=m,state_send_ns=jt,target_send_ns=mt)
    def response(clock,data):
        sim=dict(joint_names=AXES,t_ns=clock,q=data[:,10:26],dq=data[:,26:42])
        return jr.estimate_response(w,evt,sim)['joints']
    imu_t=r['raw_imu_send_ns']
    for age in [50,100,200]:
        i=imu_t.searchsorted(stamp-age*MS,'right')-1
        b=imu_t[i]
        k=jt.searchsorted(b,'right')-1
        assert 0<=stamp-age*MS-b<=10*MS and 0<=b-jt[k]<=4*MS
        init,_=dr.s.initialize(world,ids,r['raw_imu'][i],s[k,:,0],s[k,:,1],1)
        clock=np.arange(b,stamp+80*MS,STEP)
        for delay,arm in [(0,'record'),(5.5,'wheel55')]:
            u=arm_tape(arm,b,clock,mt,m[:,:,:6],None,None)
            x,tau=replay(world,init,u)
            primary=response(clock,x)
            head=dict(**key,age_ms=age,wheel_delay_ms=delay,release_ns=stamp,imu_ns=b,joint_ns=jt[k])
            rows['积分'].append(dict(**head,commands=digest(u),result=digest(x,tau),
                 samples=len(x),start_z=x[0,2],min_z=x[:,2].min(),max_tilt=np.degrees(np.arccos(np.clip(1-2*(x[:,4]**2+x[:,5]**2),-1,1))).max()))
            for j,entry in enumerate(primary):
                actual,sim=entry['real'],entry['sim']
                assert entry['joint']==AXES[j] and entry['command_ns']==stamp
                match=compare(actual,sim)
                control=None
                if actual['status']=='estimated' and actual['channel']=='dq':
                    at=stamp+int((4 if j<4 else 0 if j<12 else delay)*MS)
                    ablate=frozen(u,clock,at,j)
                    alt,_=replay(world,init,ablate)
                    np.testing.assert_array_equal(alt[:clock.searchsorted(at)+1],x[:clock.searchsorted(at)+1])
                    # Use the original release and original direction only as a probe on this simulated signal.
                    control=response(clock,alt)[j]['sim']
                d=dict(**head,axis=AXES[j],changes=int(changes[idx].sum()),held=int(quiet[idx,j]),alone=int(alone[idx,j]))
                for prefix,res in [('actual',actual),('sim',sim),('hold',control or {})]:
                    limits=res.get('interval_ms') or (None,None)
                    for name,value in [('status',res.get('status')),('channel',res.get('channel')),
                            ('low_ms',limits[0]),('high_ms',limits[1]),('first_ns',res.get('first_feedback_ns')),
                            ('confirm_ns',res.get('confirmation_ns')),('threshold',res.get('dq_threshold_rad_s')),
                            ('effort_nm',res.get('command_effort_change_nm_at_baseline'))]:
                        d[prefix+'_'+name]=value
                values=match or (None,None,None,None)
                rows['边沿'].append(dict(**d,delta_ms=values[0],min_ms=values[1],max_ms=values[2],verdict=decision(match)))

def mismatch(rows,key,jt,s,mt,m,tick,mit,k,h,clock,stamp,off):
    jt_slice=slice(*jt.searchsorted([stamp,off]))
    jp=jt[jt_slice]
    observed=s[jt_slice]
    prediction=grid(clock,h,jp,STEP)
    # Match only issued policy values, not intermediate MIT heartbeats.
    slot=tick[k];take=slots(mt,slot)
    use=(mt[take]>=stamp)&(mt[take]<off)
    act=m[take[use]]
    prd=mit[k[use]]
    target_ns=mt[take[use]]
    a=np.column_stack((act[:,:12,0],act[:,12:,1]))
    p=np.column_stack((prd[:,:12,0],prd[:,12:,1]))
    b=np.column_stack((observed[:,:12,0],observed[:,12:,1]))
    q=np.column_stack((prediction[:,10:22],prediction[:,38:42]))
    for kind,t,real,sim,gap in [('MIT',target_ns,a,p,21*MS),('feedback',jp,b,q,4*MS)]:
        for j,axis in enumerate(AXES):
            error=sim[:,j]-real[:,j]
            sd=float(np.std(real[:,j]))
            limit=.02 if j<12 else .15
            d=dict(**key,signal=kind,axis=axis,unit='rad' if j<12 else 'rad/s',n=len(t),
                   first_ns=t[0],last_ns=t[-1],sd=sd,rmse=float(np.sqrt(np.mean(error**2))))
            for label,threshold in [('half',.5*limit),('main',limit),('double',2*limit),('proportional',max(.3*sd,.5*limit))]:
                x=first(t,error,threshold,gap)
                d[label+'_ms']=(x-stamp)/MS if x is not None else None
                d[label+'_diff']=error[t.searchsorted(x)] if x is not None else None
            rows['失配'].append(d)

def cycle(rows,key,jt,s,mt,m,tick,mit,h,clock,on,off):
    t=np.arange(on,off,5*MS)
    ref=grid(mt,m,t,4*MS);pred=grid(tick,mit,t,10*MS)
    x=grid(jt,s,t,4*MS);v=grid(clock,h,t,STEP)
    a=[modes(x[:,:4,0])[:,3],modes(ref[:,:4,0])[:,2]]
    b=[modes(v[:,10:14])[:,3],modes(pred[:,:4,0])[:,2]]
    for i in (4,8,12):
        j=1 if i==12 else 0
        a.append(modes(ref[:,i:i+4,j])[:,3])
        b.append(modes(pred[:,i:i+4,j])[:,3])
    a.append(modes(x[:,12:,1])[:,3]);b.append(modes(v[:,38:])[:,3])
    for n in range(2,6):
        a[n]-=a[n].mean();b[n]-=b[n].mean()
    for width in [35,55,75]:
        for scale in [.75,1.,1.25]:
            case=dict(**key,width_ms=width,factor=scale)
            events=[]
            for i,(name,y,z) in enumerate(zip(LABELS,a,b,strict=True)):
                threshold=scale*([.015,.06][i] if i<2 else y.std()*.6)
                left,right=[rises(x,threshold,width) for x in (y,z)]
                status,links=pairs(left,right)
                events.append((left,right))
                valid=status in ('ok','tail')
                lag=np.array([b-a for a,b in links]) if valid else None
                rows['周期'].append(dict(**case,channel=name,threshold=threshold,n_real=len(left),n_sim=len(right),
                   state=status,first_ms=lag[0] if valid else None,last_ms=lag[-1] if valid else None,
                   growth_ms=lag[-1]-lag[0] if valid else None,
                   real_step_ms=np.mean(np.diff(left[:len(links)])) if valid else None,
                   sim_step_ms=np.mean(np.diff(right[:len(links)])) if valid else None))
                if width==55 and scale==1.:
                    for k,(l,r) in enumerate(zip_longest(left,right),1):
                        rows['过零'].append(dict(**key,channel=name,state=status,ordinal=k,real_ms=l,sim_ms=r,
                           delta_ms=r-l if valid and l is not None and r is not None else None))
            for ref_name,idx in [('ufront',1),('speed',5)]:
                offsets=[]
                for branch in [0,1]:
                    arr=relative(events[4][branch],events[idx][branch]) if idx==5 else relative(events[idx][branch],events[4][branch])
                    offsets.append(arr)
                ok=all(x is not None for x in offsets) and pairs(*events[4])[0]=='ok' and pairs(*events[idx])[0]=='ok'
                for j,(left,right) in enumerate(zip_longest(*(x if x is not None else [None] for x in offsets)),1):
                    rows['同周期'].append(dict(**case,comparison='speed_minus_wheel' if idx==5 else 'wheel_minus_hip',paired=int(ok),
                        ordinal=j,real_ms=left,sim_ms=right,delta_ms=right-left if ok else None))

def run(job):
    key,on,off,r,a,perm,gaps,_=job
    ref=next(x for x in read(OLD) if x['clip']==key)
    assert (int(ref['on']),int(ref['off']))==(on,off) and tuple(a['names'])==AXES
    z,state,prior=plant.predict(key,r,a,set())
    proof=digest(z['history'],z['mit'])
    assert proof==ref['forecast'] and prior<a['t'][0]
    mt,m=r['raw_target_send_ns'],r['raw_target'][:,perm]
    jt,s=r['send_ns'],r['state'][:,perm]
    assert not s[:,:,6].any() and np.all(s[:,:,5]==4096)
    i=transition(mt,m[:,:,:6],on,off)
    stamp=mt[i]
    w=state['world'];ids=rec.sim.verify_model(w.model,AXES)
    rows=defaultdict(list)
    tag=dict(clip=key,kind=ref['kind'])
    gather(rows,tag,mt,m,jt,s,i,r,w,ids)
    with np.load(BEFORE/'复演'/key/'m00.npz',allow_pickle=False) as store:
        h,tick,mit,k=[store[x] for x in ('history','tick','mit','fired')]
    assert digest(h,mit)==proof and np.array_equal(z['tick'],tick)
    si=np.flatnonzero((tick>=on)&(mit[:,12,4]==3))[0]
    assert np.all(mit[si,12:,4]==3) and np.all(mit[si-1,12:,4]==5)
    clock=a['t'][0]+np.arange(len(h))*STEP
    mismatch(rows,tag,jt,s,mt,m,tick,mit,k,h,clock,stamp,off)
    cycle(rows,tag,jt,s,mt,m,tick,mit,h,clock,on,off)
    from .phase_local import prefix,local
    prefix(rows,tag,jt,s,mt,m,tick,mit,k,h,clock,stamp)
    local(rows,tag,jt,s,mt,m,r,w,ids,on,off)
    rows['输入'].append(dict(**tag,on=on,off=off,real=stamp,sim=tick[si],request_ms=(stamp-on)/MS,
        slot_delta_us=(tick[si]-stamp)/1000,forecast=proof,**gaps))
    return rows

def main(dest):
    assert __debug__ and dest.parent==ROOT and not dest.exists() and Path(os.environ['TMPDIR']).resolve()==ROOT
    assert sha(BEFORE.parent/'SHA256SUMS')==PIN and sha(URDF)==SHA
    jobs,files=rec.records()
    all_rows=defaultdict(list)
    with ProcessPoolExecutor(5,mp_context=get_context('fork')) as pool:
        for rows in pool.map(run,[rec.extract(*j) for j in jobs]):
            for name,result in rows.items():all_rows[name].extend(result)
    assert len(all_rows['输入'])==8 and len(all_rows['边沿'])==768 and len(all_rows['失配'])==256
    dest.mkdir()
    for name,result in all_rows.items():table(dest/(name+'.csv'),result)
    write(dest/'摘要.json',dict(session='C',scope='development',urdf=SHA,parent=PIN,source=files,
     code={p.name:sha(p) for p in [ROOT/'plan.md',Path(jr.__file__),*sorted(Path(__file__).parent.glob('phase*.py'))]},
     axes=AXES,sim=mujoco.__version__,numpy=np.__version__,rows={name:len(x) for name,x in all_rows.items()}))
    print({name:len(x) for name,x in all_rows.items()})
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
