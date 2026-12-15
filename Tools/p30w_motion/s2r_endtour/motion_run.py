"""Offline-only history-bound comparisons of 13 stops at four starts."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
import json,sys
import mujoco as mj
import numpy as np
from s2r_sameworld import dynamics_run as dr
from s2r_sameworld.dynamics_run import (TRAIN,TEST,ABORT,MS,STEP,LAG,AXES,COAST,real,coast,coast_source,
    held,sample,vertical,at_joint,estimated,predicted,LEADS,rms,read,write,save,sha,simulate)
from .motion import check
from .motion_observer import observe,ARMS,LEGS,history_rows,estimates
from .motion_truth import virtual

HERE=dr.HERE.parents[1]/'task_p30w_s2r_endtour/motion'
PIN='68c4c4139100e18540705fa197dc6ee721288d8c340f56c34f896204c505840c'
GROUP='a3946c175fdec4e029b464075b6f0ac36bfd723b7e31411df7457cf3538e7800'
CORE=('motion','motion_run','motion_observer','motion_truth')

def pins():
    src=Path(__file__).parent
    return {p.name:sha(p) for p in [HERE/'plan.md',*[src/(n+'.py') for n in CORE]]}

def verify():
    check(sha(dr.HERE.parent/'SHA256SUMS')==PIN and sha(dr.HERE/'SHA256SUMS')==GROUP,'upstream digest')
    for line in (dr.HERE/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        check(sha(real.ROOT/name)==h,'upstream contents')
    check(pins()==json.loads((HERE/'frozen.json').read_text()),'protocol')
    dr.verify()

def trial(key):
    w,ids=dr.world()
    anchors={int(x['lead']):x for x in read(dr.HERE/'正式/回放.csv') if x['key']==key and x['arm']=='base'}
    check(set(anchors)==set(LEADS),'baseline')
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    check(not j[:,:,6].any() and not dr.s.jumps(u[mt.searchsorted(hold-260*MS):mt.searchsorted(hold+410*MS)]),'target')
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
        ref=anchors[lead]
        ii,jj=dr.s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        at=it[ii]
        origin,_=dr.s.initialize(w,ids,imu[ii],j[jj,:,0],j[jj,:,1],0)
        for seq,limit in ((it,10),(jt,4),(mt,4)):
            left,right=seq.searchsorted([at-4*MS,t[-1]])
            check(0<left<right<len(seq) and np.max(np.diff(seq[left-1:right+1]))<=limit*MS,'source gap')
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        ix=grid.searchsorted(t,'right')-1
        check(ix.min()>=0 and max(t-grid[ix])<STEP and ref['source']==src and ref['target']==target
              and int(ref['seed'])==at and jt[jj]==int(ref['feedback']) and
              (ref['status']=='aborted')==(key in ABORT),'matched source')
        tag=dict(key=key,session=key[0],lead=lead,seed=at)
        # Recover forces using synthetic observations before opening the real-history slice.
        virtual_rows,trace0,tau0,norm0=virtual(tag,w,ids,origin,tape,STEP)
        out['已知支撑'].extend(virtual_rows)
        mid=mt.searchsorted(at,'right')
        ans,im,jo,cmd=observe(w,ids,it[:ii+1],imu[:ii+1],jt[:jj+1],j[:jj+1],mt[:mid],u[:mid],at,LAG)
        check(im[-1]==ii and jo[-1]==jj and mt[cmd].max()<=at,'causal')
        history=real.fingerprint(it[im],imu[im],jt[jo],j[jo],mt[cmd],u[cmd,np.arange(16)])
        out['起点前'].extend(history_rows(tag,ans,it[im],jt[jo],mt[cmd]))
        out['支撑估计'].extend(estimates(tag,ans))
        for arm in ARMS:
            velocity=ans['vz'][arm]
            d=copy(origin)
            d.qvel[2]=velocity
            mj.mj_forward(w.model,d)
            d.qacc_warmstart[:]=0.
            check(np.array_equal(d.qpos,origin.qpos) and np.array_equal(d.qvel[3:],origin.qvel[3:])
                and not d.qvel[:2].any() and not origin.qvel[:3].any(),'isolated velocity')
            x,tau,loads,_,imp,info=simulate(w,ids,d,tape,'base')
            trace=real.fingerprint(x,tau)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            residual=sign*(sim[:,1]-sim[0,1]-(imp[ix]-imp[ix[0]]).sum(axis=1))
            check(abs(residual).max()<.03,'angular closure')
            common=dict(**tag,arm=arm,status=ref['status'])
            metric=dict(**common,history=history,vz=velocity,hold=hold,feedback=jt[jj],history_start=it[im[0]],
                   previous_mit=mt[cmd].max(),start_ns=t[0],end_ns=t[-1],target=target,source=src,trace=trace,
                   measured=truth[-1],sim=angles[-1],err=angles[-1]-truth[-1],abs_deg=abs(angles[-1]-truth[-1]),
                   err180=angles[stop]-truth[stop],entry_h=(sim[0,1]-raw[0,1])*sign,closure=abs(residual).max(),
                   tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                   gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth))
            if arm=='base':
                check(all(str(metric[k])==ref[k] for k in ('trace','target','source','seed','measured','sim',
                        'leg','wheel','gyro','entry_h','err','tilt','feedback','end_ns','start_ns')),'anchor '+key)
                check(np.array_equal(x[:161],trace0) and np.array_equal(tau[:161],tau0) and
                      np.max(np.abs(norm0-loads[:161]))<1e-8,'synthetic truth same replay')
            out['回放'].append(metric)
            out['逐轴'].extend(dict(**common,axis=name,unit='rad' if a<12 else 'rad/s',
                 rmse=rms(err[:,a]),bias=err[:,a].mean(),peak=max(abs(err[:,a]))) for a,name in enumerate(AXES))
            for wheel,leg in enumerate(LEGS):
                out['轮地'].append(dict(**common,leg=leg,vz=velocity,
                  prev_normal=ans['loads']['dynamic']['normal'][wheel],
                  first20=loads[:40,wheel].mean(),load_to_hold=loads[:ix[0],wheel].mean(),
                  above10_ms=(loads[:ix[0],wheel]>10).sum()*.5,
                  impulse_to_hold=imp[ix[0],wheel]*sign,impulse_after=(imp[ix[-1],wheel]-imp[ix[0],wheel])*sign))
    check(locks==json.loads((COAST/'补充来源.json').read_text()),'changed input')
    return out

def run(dest):
    verify()
    dest.mkdir()
    rows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            for key,tables in zip(keys,pool.map(trial,keys),strict=True):
                for label,table in tables.items():rows[label].extend(table)
                print(key,len(tables['回放']),flush=True)
            if keys==TRAIN:
                save(dest/'C组.csv',rows['回放'])
                write(dest/'冻结.json',dict(parent=PIN,group=GROUP,sha=sha(dest/'C组.csv'),
                      methods=ARMS,train=TRAIN,test=TEST,code=pins()))
    verify()
    for name,size in [('回放',364),('逐轴',5824),('支撑估计',156),('起点前',1040),('轮地',1456),('已知支撑',1040)]:
        check(len(rows[name])==size,name)
        save(dest/(name+'.csv'),rows[name])
    print('all',len(rows['回放']),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
