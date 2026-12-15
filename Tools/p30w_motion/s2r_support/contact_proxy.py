"""Check wheel-edge height and inter-wheel velocity consistency on native feedback times."""
import numpy as np
from s2r_pivot.grip_math import imugrid
from s2r_stride.slip_replay import kinematics
from s2r_stride.slip import estimate
from .contact import span_end
from .contact_trace import require,real,STEP,MS,sample,LEGS

def observed(r,p,grid):
    jt=r['send_ns']
    sl=slice(*jt.searchsorted([grid[0],span_end(grid)]))
    t=jt[sl]
    gyro,xyzw=imugrid(t,r['raw_imu_send_ns'],r['raw_imu'])
    q=r['q'][sl][:,p]
    v=r['dq'][sl][:,p]
    require((np.diff(t)>0).all() and np.diff(t).max()<=4*MS and len(t)==2000,'native support')
    return t,np.c_[np.zeros((len(t),3)),xyzw[:,[3,0,1,2]],gyro,q,v]

def proxy(data,case,z):
    r,a,p,grid,state,*_=data
    t,obs=observed(r,p,grid)
    x=obs if z is None else sample(grid,z['state'],t,STEP)
    height,vel,err=kinematics(state['world'],a['names'],x)
    low=height-height.min(axis=1)[:,None]
    if z is not None:
        ref=sample(grid,z['edge'],t,STEP)
        np.testing.assert_allclose(ref,height,atol=1e-10,rtol=0)
        support=sample(grid,z['load'],t,STEP)>10
    start=grid[0]
    offset=(t-start)/MS
    rows=[]
    for mm in (2,5,10,20):
        near=low<=mm*.001
        incompat=estimate(vel['edge'],near)
        def pack(left,right):
            sl=(offset>=left)&(offset<right)
            mask=near[sl]
            valid=sl&np.isfinite(incompat)
            n=mask.sum(1)
            row=dict(case=case,start_ms=left,stop_ms=right,threshold_mm=mm,
                   frames=int(sl.sum()),n2=int(valid.sum()),mean_near=n.mean(),low_pair_ms_nominal=(n<=1).sum()*2,
                   incompatible_rms=real.rms(incompat[valid]) if valid.any() else None,rigid_error=err)
            for j,name in enumerate(LEGS):
                row[name+'_relative_mm']=low[sl,j].mean()*1000
                row[name+'_close']=mask[:,j].mean()
            if z is not None:
                truth=support[sl]
                row.update(tp=(truth&mask).sum(),fp=(~truth&mask).sum(),fn=(truth&~mask).sum(),tn=(~truth&~mask).sum())
            else:row.update(tp=None,fp=None,fn=None,tn=None)
            return row
        rows.append(pack(0,2200))
        rows.extend(pack(k,k+100) for k in range(0,3000,100))
    return rows

def offsets(data):
    """Pure FK sensitivity to the reference angle convention, never changes dynamics."""
    r,a,p,grid,state,*_=data
    w=state['world']
    ref=w.model.qpos0[w.qi[:12]]
    rows=[]
    for left in (-2800,0):
        l,h=grid[0]+left*MS,grid[0]+(left+200)*MS
        times=r['send_ns']
        sl=slice(*times.searchsorted([l,h]))
        stamps=times[sl]
        gyro,xyzw=imugrid(stamps,r['raw_imu_send_ns'],r['raw_imu'])
        q,dq=r['q'][sl][:,p],r['dq'][sl][:,p]
        cmd=r['cmd'][r['cmd_t'].searchsorted(l,'right')-1:r['cmd_t'].searchsorted(h)]
        require(len(stamps)==100 and not cmd.any() and (left==0 or
           (np.max(abs(gyro))<.05 and np.max(abs(dq))<.05)),'static support')
        for qsign in (0,1,-1):
            a1=np.c_[np.zeros((len(stamps),3)),xyzw[:,[3,0,1,2]],gyro,q,dq]
            a1[:,10:22]+=qsign*ref
            heights,_,_=kinematics(w,a['names'],a1)
            rel=heights-heights.min(1)[:,None]
            diff=np.ptp(heights,axis=1)*1000
            rows.append(dict(start_ms=left,shift_qpos0=qsign,n=len(diff),range_median_mm=np.median(diff),
                range_min_mm=min(diff),range_max_mm=max(diff),gyro_max=np.max(abs(gyro)),
                q_range_max=np.max(np.ptp(a1[:,10:22],axis=0)),dq_max=np.max(abs(dq)),
                **dict(zip(LEGS,np.median(rel,axis=0)*1000))))
    return rows
