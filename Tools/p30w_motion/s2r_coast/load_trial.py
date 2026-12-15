"""Six starts, one second under original MIT, fixed hypotheses, no transport."""
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from s2r import yaw
from s2r_passage.ground_raw import source,baseline,MS,sha,PINS,BASE,D,INPUT,FILES,require
from s2r_sweep import seeded as old
from s2r_jointloop import phase
from s2r_contact import policy_clock
from .load_math import drive,pieces,index,observed,fixed
from .load_contact import wheel_ids,points,estimate,Seat,normals

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coast/load'
REFERENCE=dict(zip(old.REFERENCES,[
 '37ae16755d3aa99c75619e01d28f7d0ef53968be622000730b96a842ca4b69c3',
 '6cd86cefaabaa95f78e2ee98e386a85e7127f7c19f7b29c6572e488317df7e4d',
 '6f3971a0c60f651cd0129a2536e360e1cb4c64271e0b26839829c6e5e51443c2',
 '41f963fef2b0feba07fc3937ebbb4f9db3444c151ffe95d98280571488b4237c',
 '7243282ab64a3a570369ab5a6a0579501c22027af6f15c77a7ee86c29465b0e8',
 '4a1bde3fa343beba2edfd9e36baabbeaebe15377da330b4e00cfefcea85bd056']))
ARMS=('body','touch','equal','effort','pd','body_lag','effort_lag','bias','bias_lag')
GROUPS=dict(hip=slice(0,4),thigh=slice(4,8),calf=slice(8,12),wheel=slice(12,16))
WIN=(('stand',0,200),('early',200,1000))
STEP=old.STEP


def save(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def inputs(key):
    raw=source('D' if key[0]=='D' else key)
    z=baseline(key,raw)
    path=D/'备份/全场母源.npz' if key[0]=='D' else INPUT/(FILES[key]+'.npz')
    require(sha(path)==PINS[path],'input')
    start=z['board'][0]
    axis=list(z['axis_names'])
    order=[list(raw['joint_names']).index(k) for k in axis]
    def around(t):
        return (t>=start-240*MS)&(t<start+1010*MS)
    jt=raw['send_ns']
    sub=around(jt)
    with np.load(path) as d:
        np.testing.assert_array_equal(d['send_ns'],jt)
        require(not any('current' in k or 'loadcell' in k for k in d.files),'unexpected stream')
        tau=d['tau'][sub][:,order]
        require(np.isfinite(tau).all() and np.all(d['state_num'][sub]==4096) and
                np.all(d['err_num'][sub]==0),'feedback channel')
    mt=raw['raw_target_send_ns']
    it=raw['raw_imu_send_ns']
    c=raw['cmd_t']
    j=jt[sub]
    m=mt[around(mt)]
    i=it[around(it)]
    for t,cap in [(j,4),(m,4),(i,10),(c[around(c)],100)]:
        require(np.diff(t).max()<=cap*MS,'gap')
    target=raw['raw_target'][around(mt)][:,order,:]
    require(np.all(np.diff(target[:,:,6],axis=0)%200==1),'MIT counter')
    return dict(t=j,q=raw['q'][sub][:,order],v=raw['dq'][sub][:,order],effort=tau,
                mt=m,target=target[:,:,:6],it=i,imu=raw['raw_imu'][around(it)],
                c=c[around(c)],cmd=raw['cmd'][around(c)]),z,axis


def read(raw,query,delay):
    idx=index(raw['mt'],query,delay)
    return raw['target'][idx,np.arange(16)]


def prior(raw,start,limits):
    def p(t):return (t>=start-200*MS)&(t<=start)
    m=p(raw['t'])
    q=raw['q'][m]
    v=raw['v'][m]
    imu=raw['imu'][p(raw['it'])]
    cmd=raw['cmd'][p(raw['c'])]
    require(len(v)>=98 and len(imu)>=39 and len(cmd)>=4,'prefix')
    pre=read(raw,raw['t'][m],np.r_[np.full(4,8),np.zeros(12,dtype=int)])
    pd=drive(pre,q,v,limits)
    torque=raw['effort'][m]
    measured=dict(effort=np.median(torque,axis=0),pd=np.median(pd,axis=0))
    speed=np.max(abs(v))
    gyro=np.linalg.norm(imu[:,3:6],axis=1).max()
    acceleration=np.linalg.norm(imu[:,:3].mean(0))
    quiet=bool(speed<.05 and gyro<.03 and not np.any(cmd) and 9.5<=acceleration<=10.1)
    return (q[-1],v[-1],imu[-1]),measured,dict(prior_n=len(v),peak_dq=speed,peak_gyro=gyro,
                acceleration=acceleration,quiet=int(quiet),q_age_ms=(start-raw['t'][m][-1])/MS,
                imu_age_ms=(start-raw['it'][p(raw['it'])][-1])/MS)


def integrate(actor,ids,commands,bias):
    """No measured feedback is available to the plant during these 2,000 steps."""
    w=actor.world
    m,d=w.model,w.data
    lookup={g:i for i,g in enumerate(ids)}
    n=len(commands)
    forces=np.empty((n,4))
    effort=np.empty((n,16))
    states=np.empty((n,42))
    depth=np.empty(n)
    cap=np.minimum(commands[:,:,5],w.limit)
    for i,mit in enumerate(commands):
        states[i]=old.record(actor)
        q,v,ff,kp,kd,_=mit.T
        applied=np.clip(ff+kp*(q-observed(d.qpos[w.qi],bias))+kd*(v-d.qvel[w.vi]),-cap[i],cap[i])
        d.ctrl[w.ai]=applied
        mj.mj_step(m,d)
        np.testing.assert_allclose(applied,d.qfrc_actuator[w.vi],atol=1e-9,rtol=0)
        effort[i]=applied
        forces[i]=normals(m,d,lookup)
        depth[i]=-d.contact.dist.min(initial=0.)
    require(np.isfinite(states).all() and not any(warn.number for warn in d.warning),'solver')
    return dict(states=states,applied=effort,force=forces,depth=depth,bias=bias)


def static_rows(key,summary,loads,axis,weight):
    res=[]
    for method,l in loads.items():
        for k,n in enumerate(axis[-4:]):
            f=l['force'][k]
            res.append(dict(series=key,**summary,source=method,wheel=n[:2],weight_N=weight,
                gap_mm=l['gaps'][k]*1000,Fx=f[0],Fy=f[1],Fz=f[2],friction_margin_N=l['slack'][k],
                leg_residual_Nm=np.linalg.norm(l['residual'][k::4]),rms_residual_Nm=rms(l['residual']),
                max_balance_error=np.max(abs(l['balance']))))
    return res


def rms(x):return float(np.sqrt(np.mean(x*x)))


def assess(raw,axis,clock,delay,ran,commands,limits,meta):
    jt=raw['t']
    mask=(jt>=clock[0])&(jt<clock[0]+1000*MS)
    stamps=jt[mask]
    q=raw['q'][mask];v=raw['v'][mask]
    measured=raw['effort'][mask]
    held=clock.searchsorted(stamps,'right')-1
    sampled=drive(commands[held],q,v,limits)
    native=drive(read(raw,stamps,delay),q,v,limits)
    total,state,rounding,residue=pieces(ran['applied'][held],measured,sampled,native)
    output=dict(feedback_ns=stamps,readout=measured,measured_pd=native,
                held_pd=sampled,sim_tau=ran['applied'][held])
    rows=[]
    motion=[]
    per_axis=[]
    times=clock[::40]
    x=ran['states'][::40]
    ids=jt.searchsorted(times,'right')-1
    ii=raw['it'].searchsorted(times,'right')-1
    imu=raw['imu'][ii]
    leg=observed(x[:,10:26],ran['bias'])[:,:12]
    err=np.column_stack([leg-raw['q'][ids,:12],x[:,38:42]-raw['v'][ids,12:],x[:,7:10]-imu[:,3:6]])
    grav=old.inclination(imu[:,6:10],x[:,[4,5,6,3]])
    h=np.degrees(yaw(x[:,[4,5,6,3]])-yaw(imu[:,6:10]))
    for label,a,b in WIN:
        use=(stamps>=clock[0]+a*MS)&(stamps<clock[0]+b*MS)
        for group,select in GROUPS.items():
            block=[y[use,select] for y in (total,state,rounding,residue)]
            cross=np.mean(block[0]**2)-sum(np.mean(y**2) for y in block[1:])
            rows.append(dict(**meta,period=label,group=group,n=int(use.sum()),
                 total=rms(block[0]),state=rms(block[1]),grid=rms(block[2]),readout=rms(block[3]),
                 cross_Nm2=cross,observed=rms(measured[use,select]),simulated=rms(ran['applied'][held[use],select]),
                 half_readout=rms(.5*native[use,select]-measured[use,select]) if group=='wheel' else ''))
        for j,n in enumerate(axis):
            per_axis.append(dict(**meta,period=label,axis=n,**{name:rms(y[use,j]) for name,y in
                            zip(('total','state','grid','readout'),(total,state,rounding,residue),strict=True)}))
        k=(times>=clock[0]+a*MS)&(times<clock[0]+b*MS)
        y=h[k]-h[k][0]
        each=np.sqrt(np.mean(err[k]**2,axis=0))
        motion.append(dict(**meta,period=label,n=int(k.sum()),tilt_deg=rms(grav[k]),yaw_deg=rms(y),
                              leg=max(each[:12]),wheel=max(each[12:16]),gyro=max(each[16:]),
                              **dict(zip([*axis,'wx','wy','wz'],each,strict=True))))
    return rows,motion,per_axis,output


def trial(job):
    out,key,donor=job
    phase.WORK=policy_clock.WORK=HERE
    raw,z,axis=inputs(key)
    p=old.HERE/'正式'/(key+'_body.npz')
    require(sha(p)==REFERENCE[key],'seeded reference')
    with np.load(p) as f:
        tt=f['board'][:50];ref=f['states'][:50]
    np.testing.assert_array_equal(tt,z['board'][:50])
    a=tt[0]
    zero=dict(cmd_board_ns=np.arange(a-3500*MS,tt[-1]+40*MS,20*MS))
    zero['cmd']=np.zeros((len(zero['cmd_board_ns']),3))
    clock=a+np.arange(2000)*STEP
    cases=[]
    torque=[]
    metrics=[]
    axes=[]
    contacts=[]
    truth=[]
    for kind in (ARMS if donor is None else (*ARMS,'fixed')):
        actor=phase.independent(zero,tt,1450,z['params'])
        w=actor.world
        m=w.model
        ids=wheel_ids(m,axis)
        mass=mj.mj_getTotalmass(m)
        weight=mass*9.81
        require(m.opt.gravity[2]==-9.81 and m.opt.timestep==.0005 and
                list(actor.actor.driver.walk.names)==axis,'model')
        seed,efforts,pre=prior(raw,a,w.limit)
        delay=actor.delay[:,0].copy()
        require(np.all(delay[:4]==8) and np.all(delay[4:]==0),'seeded delay')
        if kind.endswith('_lag'):delay[12:]=11
        commands=read(raw,clock,delay)
        old.init(actor,axis,seed,'body',commands[0])
        if kind=='body':
            loads={k:estimate(actor,ids,v) for k,v in efforts.items()}
            truth=static_rows(key,pre,loads,axis,weight)
            body=w.data.qpos.copy()
        np.testing.assert_array_equal(w.data.qpos,body)
        base=kind.removesuffix('_lag')
        proxy=loads['effort']['force'][:,2]
        design={'touch':None,'equal':np.full(4,weight/4),'effort':proxy,'pd':loads['pd']['force'][:,2],
                'bias':proxy,'fixed':proxy}
        if base!='body':
            seat=Seat(actor,ids,commands[0])
            w.data.qpos[:]=seat.fit(design[base])
            w.data.qacc_warmstart[:]=0.
            mj.mj_forward(m,w.data)
        gaps=old.clearance(m,w.data,axis)
        offset=w.data.qpos[w.qi]-body[w.qi]
        change=max(abs(offset))
        dz=w.data.qpos[2]-body[2]
        bias=offset if base=='bias' else np.zeros(16)
        if base=='fixed':bias=fixed(donor,a,axis)
        if kind=='bias' and donor is None:template=(a,axis,bias)
        ran=integrate(actor,ids,commands,bias)
        states=ran['states']
        if kind=='body':np.testing.assert_array_equal(states[::40],ref)
        meta=dict(series=key,arm=kind,quiet=pre['quiet'])
        f=ran['force']
        total=f.sum(1)
        peak=np.rad2deg(np.arccos(np.clip(1-2*np.sum(states[:,4:6]**2,axis=1),-1,1))).max()
        for j,n in enumerate(axis[-4:]):
            ix=np.flatnonzero(f[:,j]>15.)
            contacts.append(dict(**meta,wheel=n[:2],gap_mm=1000*gaps[j],proxy_effort_N=proxy[j],
                         proxy_pd_N=design['pd'][j],first15_ms=.5*ix[0] if len(ix) else '',
                         f0=f[0,j],peak10=f[:20,j].max(),mean20=f[:40,j].mean(),
                         mean200=f[:400,j].mean(),mean_early=f[400:,j].mean()))
        err,motion,each,feedback=assess(raw,axis,clock,delay,ran,commands,w.limit,meta)
        metrics+=motion
        axes+=each
        torque+=err
        data=out/(key+'_'+kind+'.npz')
        with data.open('xb') as file:
            np.savez_compressed(file,clock_ns=clock,axis=axis,wheel_order=axis[-4:],delay_ticks=delay,
                                mit=commands,**ran,**feedback)
        cases.append(dict(**meta,max_delta_rad=change,dz_mm=1000*dz,max_depth_mm=ran['depth'].max()*1000,
                initial_N=total[0],peak10_N=total[:20].max(),peak200_N=total[:400].max(),
                f0_rmse_proxy_N=rms(f[0]-proxy),f20_rmse_proxy_N=rms(f[:40].mean(0)-proxy),
                f200_rmse_proxy_N=rms(f[:400].mean(0)-proxy),peak_tilt_deg=peak,trace=sha(data),
                **dict(zip(axis[:12],offset[:12],strict=True))))
        print(key,kind,pre['quiet'],np.rint(f[0]).astype(int),round(motion[1]['yaw_deg'],4),flush=True)
    return truth,cases,contacts,torque,metrics,axes,template if donor is None else None


def run(out):
    out.mkdir()
    first=trial((out,'CL2',None))
    stamp,axis,bias=first[-1]
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=[first,*pool.map(trial,[(out,k,first[-1]) for k in REFERENCE if k!='CL2'])]
    for i,label in enumerate(('静力估计','接触初态','各轮','力矩分项','轨迹','逐轴')):
        save(out,label,[r for batch in data for r in batch[i]])
    receipt=dict(references=REFERENCE,inputs={str(k.relative_to(BASE)):v for k,v in PINS.items()},
          sources={f.name:sha(f) for f in [*sorted(Path(__file__).parent.glob('load_*.py')),Path(old.__file__),HERE/'plan.md']},
          arms=ARMS,extra='fixed',donor=dict(series='CL2',start_ns=int(stamp),axis=axis,bias=bias.tolist()),
          rollouts=sum(len(batch[1]) for batch in data),mujoco=mj.__version__,numpy=np.__version__)
    (out/'回执.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
