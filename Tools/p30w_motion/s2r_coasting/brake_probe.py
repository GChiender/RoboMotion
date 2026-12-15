"""After scoring, bound rigid contact inconsistency and compare the longest clean zero holds."""
import csv,json,sys
from pathlib import Path
import numpy as np
import mujoco as mj
from s2r_coast.load_contact import points,jac,wheel_ids
from s2r_coast.load_math import drive
from s2r_margin.gravity import sample
from . import brake_sim as sim
from .brake_sim import HERE,CHECK,DEV,MS,require,sha,labels
from .brake_score import table,WINDOWS,rms,last_quiet,rotation,write,end_still,pins
from .brake_math import residual,force


def clean_end(raw,at,final):
    t=raw['cmd_t']
    after=t[(t>at)&np.any(raw['cmd']!=0,axis=1)]
    return min([at+5500*MS,final]+([after[0]-1] if len(after) else []))


def torque(mt,mit,jt,q,v,cap):
    i=mt.searchsorted(jt,'right')-1
    require(i.min()>=0 and (jt-mt[i]).max()<=4*MS,'MIT coverage')
    return drive(mit[i],q,v,cap)


def geom(w,ids,quat,omega,q,v):
    """Reconstruct wheel material-point velocities up to common base translation."""
    m=w.model
    d=mj.MjData(m)
    d.qvel[:3]=0.
    mid=[];edge=[];gaps=[]
    for quat1,ang,joint,speed in zip(quat,omega,q,v,strict=True):
        d.qpos[3:7]=quat1/np.linalg.norm(quat1)
        d.qvel[3:6]=ang
        d.qpos[w.qi]=joint
        d.qvel[w.vi]=speed
        mj.mj_fwdPosition(m,d)
        a,b=points(m,d,ids)
        mid.append((jac(m,d,ids,a)@d.qvel)[:,:2])
        edge.append((jac(m,d,ids,b)@d.qvel)[:,:2])
        gaps.append(b[:,2]-b[:,2].min())
    return np.array(mid),np.array(edge),np.asarray(gaps)


def measure(w,raw,order,ids,effort,at,end,best):
    lo=at-1000*MS
    jt=raw['send_ns']
    j=np.flatnonzero((jt>lo-10*MS)&(jt<=end+10*MS))
    it=raw['raw_imu_send_ns']
    k=np.flatnonzero((it>lo)&(it<=end))
    mt=raw['raw_target_send_ns']
    h=np.flatnonzero((mt>lo-12*MS)&(mt<=end+10*MS))
    imu=raw['raw_imu'][k]
    q=raw['q'][j][:,order]
    v=raw['dq'][j][:,order]
    tg=raw['raw_target'][h][:,order,:6]
    hold=(jt[j]>lo)&(jt[j]<=end)
    stamp=jt[j[hold]]
    u=tg[:,-4:]
    pd=torque(mt[h],u,stamp,q[hold,-4:],v[hold,-4:],w.limit[-4:])
    read=effort[j[hold]][:,order[-4:]]
    require(np.isfinite(read).all(),'effort')
    probe=dict(t=it[k],imu=imu,jt=stamp,q=q[hold],v=v[hold],mt=mt[h],mit=tg,
               reported=read,pd=pd,resistance=force(v[hold,-4:],best))
    for label,shift in [('before',-2),('now',0),('after',2)]:
        state=sample(jt[j],np.c_[q,v],it[k]+shift*MS)
        a,b,z=geom(w,ids,imu[:,[9,6,7,8]],imu[:,3:6],state[:,:16],state[:,16:])
        probe[label+'_r4'],probe[label+'_r3']=residual(a)
        if not shift:
            probe.update(mid=a,edge=b,gap=z)
            probe['edge_r4'],probe['edge_r3']=residual(b)
    return probe


def ranges(event,at,end,probe):
    p=probe
    for name,a,b in WINDOWS+(('last',0,(end-at)/MS),):
        lo=at+a*MS;hi=at+b*MS
        if hi>end:continue
        ix=(p['t']>lo)&(p['t']<=hi)
        j=(p['jt']>lo)&(p['jt']<=hi)
        v=p['v'][j,-4:]
        y=p['reported'][j]
        z=p['pd'][j]
        yield dict(event=event,phase=name,count=ix.sum(),wheels=v.size,avg_spread_mm=1000*p['gap'][ix].max(1).mean(),
                   pinned=(abs(p['q'][j,-4:])>=12.49).sum(),floor=(abs(v)<=.002).sum(),
                   wheel=rms(v),reported_Nm=rms(y),PD_Nm=rms(z),raw_error_Nm=rms(z-y),
                   double_error_Nm=rms(z-2*y),resistance_proxy_Nm=rms(p['resistance'][j]),
                   **{k+'_mm_s':1000*rms(v[ix]) for k,v in p.items() if k.endswith(('_r3','_r4'))})


def still(event,at,end,p,branch,z):
    grid=z['t']
    mask=(grid>at)&(grid<=min(end,p['t'][-1]))
    times=grid[mask]
    x=z['x'][mask]
    i=p['t'].searchsorted(times,'right')-1
    real=p['imu'][i]
    yaw=rotation(p['t'],p['imu'][:,6:10],at,times[-1])
    pred=rotation(grid,z['x'][:,[4,5,6,3]],at,times[-1])
    real_quiet=last_quiet(real[:,5])
    sim_quiet=last_quiet(x[:,9])
    quiet=end_still(x[:,9],z['vxy'][mask])
    return dict(event=event,branch=branch,span_ms=(times[-1]-at)/MS,
                real_gyro_confirm_ms=(times[real_quiet//20-1]-at)/MS if real_quiet else None,
                sim_gyro_confirm_ms=(times[sim_quiet//20-1]-at)/MS if sim_quiet else None,
                sim_still=int(quiet),real_deg=yaw,sim_deg=pred,error_deg=pred-yaw,
                supported=int(real_quiet is not None and quiet))


def process(out,key,raw,args,best):
    sim.phase.WORK=sim.policy_clock.WORK=HERE
    w=sim.phase.independent(args['cmd'],args['t'],sim.old.LAG,args['params']).world
    names=args['names']
    order=[list(raw['joint_names']).index(k) for k in names]
    ids=wheel_ids(w.model,names)
    path=sim.D/'备份/全场母源.npz' if key in CHECK else sim.INPUT/(sim.FILES[key]+'.npz')
    require(sha(path)==sim.PINS[path],'archive')
    with np.load(path) as ref:
        effort=ref['tau']
        state=ref['state_num']
        err=ref['err_num']
    rows=[];last=[]
    for index,(event,at) in enumerate(labels(raw,key).items(),1):
        end=clean_end(raw,at,args['t'][-1])
        in_range=(raw['send_ns']>at-1000*MS)&(raw['send_ns']<=end)
        require(np.all(state[in_range]==4096) and not np.any(err[in_range]),'drive state')
        p=measure(w,raw,order,ids,effort,at,end,best)
        rows.extend(ranges(event,at,end,p))
        with (out/f'{event}_probe.npz').open('xb') as fp:
            np.savez_compressed(fp,**p,names=names,at=at,end=end)
        for label,n,i in [('sr9',0,0),('full',best,0),('paired',best,index)]:
            with np.load(sim.file(out,key,n,i)) as s:z=dict(s)
            last.append(still(event,at,end,p,label,z))
    return rows,last


def summarize(out):
    with (out/'逐窗.csv').open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
    for group in ['C','D']:
        for name,a,b in WINDOWS:
            for arm in ['sr9','full','paired']:
                sub=[r for r in data if r['series'][0]==group and r['branch']==arm
                    and r['phase']==name and r['status']=='ok']
                if not sub:continue
                metrics=('leg','wheel','gyro','inclination','abs_yaw','mit_leg_rad','physical_slip_mm_s','supported_fraction')
                counts=('leg_ok','wheel_ok','gyro_ok','incl_ok')
                yield dict(session=group,phase=name,branch=arm,n=len(sub),
                   **{k:np.mean([float(r[k]) for r in sub]) for k in metrics},
                   **{k:sum(int(r[k]) for r in sub) for k in counts})


def run(out):
    lock=json.loads((out/'冻结.json').read_text())
    require(pins(out)==lock['pins'] and lock['baseline']==sim.LOCK,'freeze')
    rows=[];last=[]
    for keys in (DEV,CHECK):
        for key,raw,args,_ in sim.read(keys):
            a,b=process(out,key,raw,args,lock['slot'])
            rows+=a;last+=b
    table(out,'轮缘与力矩',rows)
    table(out,'末段',last)
    table(out,'分组',list(summarize(out)))
    receipt=dict(identity='P30W-C0-HW0D3',session_C='aborted',session_D='manual',sample='historical',
         inputs={str(k):v for k,v in sim.PINS.items()},source=sha(Path(__file__)),
         files={f.name:sha(f) for f in sorted(out.iterdir()) if f.suffix in ('.csv','.npz','.json')},
         jobs=40,examples=8,dt=.0005,step_s=.020,mujoco=mj.__version__,numpy=np.__version__)
    write(out/'回执.json',receipt)


if __name__=='__main__':run(Path(sys.argv[1]))
