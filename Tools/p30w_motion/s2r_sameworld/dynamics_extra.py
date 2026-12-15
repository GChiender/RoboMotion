"""Vertical support-history experiment after the geometric comparisons."""
from copy import copy
from s2r_coast.load_contact import points
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
from . import dynamics_run as dr
from .dynamics_run import (s,b,TRAIN,TEST,COAST,MS,STEP,LAG,real,sample,held,require,sha,
    coast,coast_source,AXES,read,save,write,rms,vertical,simulate,predicted,estimated,at_joint)
from .dynamics_vertical import estimate
from .dynamics_inertial import speed
TRIALS={'vz':('base',1.),'reverse':('base',-1.),'vzround':('round50',1.)}

ADDED={'comp80':'base','comp40':'base','raw80':'base','combo80':'round50'}

def replay(item):
    key,anchors=item
    w,ids=dr.world()
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    data,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    require(not any(x['unequal'] for x in mirror),'duplicate')
    jt,j,_=data['state'];it,imu,_=data['imu'];mt,u,_=data['target']
    perm=b.base.order(b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    require(not j[:,:,6].any(),'joint fault')
    hold=int(row['hold'])
    sign=int(row['sign'])
    i,l=it.searchsorted([hold,hold+400*MS])
    t=it[i:l+1]
    z=imu[i:l+1]
    truth=coast.angles(t,z)[:,0]*sign
    raw=estimated(w,z,at_joint(t,jt,j,'last'))
    st=slice(*jt.searchsorted([hold,hold+400*MS]))
    times=jt[st]
    expected=np.c_[j[st,:12,0],j[st,12:,1]]
    stop=int(np.abs(t-hold-180*MS).argmin())
    out=defaultdict(list)
    require(len(anchors)==len(dr.LEADS),'roster')
    for a in anchors:
        lead=int(a['lead'])
        ii,jj=s.locate(it,jt,hold,lead*MS,10*MS,4*MS)
        require(ii>=16,'history')
        pos=np.arange(ii-16,ii+1)
        q=jt.searchsorted(it[pos],'right')-1
        require(min(q)>=0 and q[-1]==jj,'joint clock')
        heights=[]
        for ix,jx in zip(pos,q,strict=True):
            origin,_=s.initialize(w,ids,imu[ix],j[jx,:,0],j[jx,:,1],0)
            heights.append(origin.qpos[2])
        require(np.all((it[pos]-jt[q]>=0)&(it[pos]-jt[q]<=4*MS)) and np.all(np.diff(q)>0),'past')
        acc=(vertical(imu[pos,6:])*imu[pos,:3]).sum(1)-9.81
        vz=estimate(it[pos[-5:]],jt[q[-5:]],heights[-5:])
        hh=real.fingerprint(it[pos],imu[pos],jt[q],j[q])
        long=speed(it[pos],heights,acc)
        brief=speed(it[pos[-9:]],heights[-9:],acc[-9:])
        uncorrected=speed(it[pos],heights,np.zeros_like(acc))
        speeds=dict(comp80=long,comp40=brief,raw80=uncorrected,combo80=long)
        out['惯性高度'].extend(dict(key=key,lead=lead,seed=it[ii],imu=it[k],feedback=jt[g],
            height=h,az=az,history=hh) for k,g,h,az in zip(pos,q,heights,acc,strict=True))
        pos,q,heights=pos[-5:],q[-5:],heights[-5:]
        at=it[ii]
        grid=np.arange(at,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        src=real.fingerprint(it[ii:l+1],imu[ii:l+1],jt[jj:st.stop],j[jj:st.stop])
        target=real.fingerprint(grid,tape)
        require(src==a['source'] and a['target']==target and float(a['measured'])==truth[-1] and
                int(a['hold'])==hold and at==int(a['seed']) and jt[jj]==int(a['feedback']),'anchor')
        history=real.fingerprint(it[pos],imu[pos],jt[q],j[q])
        out['高度'].extend(dict(key=key,lead=lead,seed=at,imu=it[k],feedback=jt[g],
            height=h,vz=vz,history=history) for k,g,h in zip(pos,q,heights,strict=True))
        ix=grid.searchsorted(t,'right')-1
        for label in (*TRIALS,*ADDED):
            if label in TRIALS:
                shape,direction=TRIALS[label]
                velocity=vz*direction
                note={'history':history}
                group='垂向'
            else:
                shape=ADDED[label]
                velocity,resid,span=speeds[label]
                group='惯性'
                note=dict(history=hh,n=9 if label=='comp40' else 17,resid_mm=resid*1000,span_mm=span*1000)
            tag=dict(key=key,session=key[0],status=a['status'],lead=lead,arm=label)
            d=copy(origin)
            d.qvel[2]=velocity
            mj.mj_forward(w.model,d)
            d.qacc_warmstart[:]=0.
            require(np.array_equal(d.qpos,origin.qpos) and np.all(origin.qvel[:3]==0)
                    and np.array_equal(d.qvel[3:],origin.qvel[3:]),'single velocity change')
            x,tau,loads,pairs,imp,info=simulate(w,ids,d,tape,shape)
            view=x[ix]
            sim=predicted(w,view)
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            tilt=np.degrees(np.arccos(np.clip((vertical(view[:,[4,5,6,3]])*vertical(z[:,6:])).sum(axis=1),-1,1)))
            state=sample(grid,x,times,STEP)
            err=np.c_[state[:,10:22],state[:,38:42]]-expected
            residual=sign*(sim[:,1]-sim[0,1]-(imp[ix]-imp[ix[0]]).sum(axis=1))
            require(abs(residual).max()<.03,'closure')
            n=ix[0]
            orig_gap=points(w.model,origin,ids)[1][:,2]*1000
            out['垂向接触'].append(dict(**tag,stamp=t[0],end_grid=grid[n],seed=at,
                duration_ms=n*STEP/MS,real_h=raw[0,1]*sign,sim_h=sim[0,1]*sign,
                **dict(zip(dr.LEGS,imp[n]*sign)),
                **dict(zip(['force_'+k for k in dr.LEGS],loads[:n].mean(axis=0))),
                **dict(zip(['loaded_'+k for k in dr.LEGS],(loads[:n]>10).sum(axis=0)*STEP/MS)),
                **dict(zip(['original_mm_'+k for k in dr.LEGS],orig_gap))))
            out[group].append(dict(**tag,**note,vz=d.qvel[2],seed=at,target=target,source=src,
                trace=real.fingerprint(x,tau),**info,measured=truth[-1],sim=angles[-1],err=angles[-1]-truth[-1],
                abs_deg=abs(angles[-1]-truth[-1]),err180=angles[stop]-truth[stop],entry_h=(sim[0,1]-raw[0,1])*sign,
                closure=abs(residual).max(),tilt=rms(tilt),peak_tilt=max(tilt),leg=rms(err[:,:12]),wheel=rms(err[:,12:]),
                gyro=rms(view[:,7:10]-z[:,3:6]),yaw_rms=rms(angles-truth)))
            out[group+'逐轴'].extend(dict(**tag,axis=name,unit='rad' if k<12 else 'rad/s',
                rmse=rms(err[:,k]),bias=err[:,k].mean(),peak=max(abs(err[:,k]))) for k,name in enumerate(AXES))
    return out

def run(dest):
    dr.verify()
    source=read(dest/'回放.csv')
    tables=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group in (TRAIN,TEST):
            args=[(k,[r for r in source if r['key']==k and r['arm']=='base']) for k in group]
            for key,d in zip(group,pool.map(replay,args),strict=True):
                for name,rows in d.items():tables[name].extend(rows)
                print('vertical',key,len(d['垂向']),len(d['惯性']),flush=True)
            if group==TRAIN:
                save(dest/'垂向C组.csv',tables['垂向'])
                save(dest/'惯性C组.csv',tables['惯性'])
                write(dest/'垂向冻结.json',dict(sha=sha(dest/'垂向C组.csv'),source=sha(dest/'回放.csv'),
                    contact_plan=sha(dr.HERE/'接触复核.md'),extra=sha(dest/'惯性C组.csv'),acc=sha(dr.HERE/'惯性计划.md'),preset=sha(dr.HERE/'追加.md'),code={f.name:sha(f) for f in
                   (Path(__file__),Path(__file__).with_name('dynamics_vertical.py'),Path(__file__).with_name('dynamics_inertial.py'))}))
    for name,count in [('垂向',156),('垂向逐轴',2496),('高度',260),('惯性',208),('惯性逐轴',3328),('惯性高度',884),('垂向接触',364)]:
        require(len(tables[name])==count,name)
        save(dest/(name+'.csv'),tables[name])
if __name__=='__main__':run(Path(sys.argv[1]))
