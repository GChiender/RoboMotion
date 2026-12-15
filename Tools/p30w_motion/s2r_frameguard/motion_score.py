"""Feedback used for scoring only. Every estimator samples at original packet clocks."""
import numpy as np
from s2r_crossdepth.phase_run import base,roll,real,sample,require,STEP
from .motion import MS,detect

def pose(t,imu,x):
    obs=imu[:,6:10]
    sim=x[:,[4,5,6,3]]
    wy=np.degrees(roll.score.yaw(obs))
    sy=np.degrees(roll.score.yaw(sim))
    return wy-wy[0],sy-sy[0],roll.score.old.inclination(obs,sim)

def imu_window(r,z,grid,l,h):
    it=r['raw_imu_send_ns']
    ids=slice(it.searchsorted(l),it.searchsorted(h))
    t=it[ids]
    require(t[0]<l+10*MS and t[-1]>h-10*MS and np.diff(t).max()<=10*MS,'imu support')
    return t,r['raw_imu'][ids],sample(grid,z['history'],t,STEP)

def angles(row,r,z,grid,on,off):
    t,imu,x=imu_window(r,z,grid,on,off)
    obs,sim,tilt=pose(t,imu,x)
    delta=sim-obs
    return dict(**row,first=int(t[0]),last=int(t[-1]),n=len(t),real_deg=obs[-1],sim_deg=sim[-1],
           end_deg=delta[-1],yaw_deg=real.rms(delta),max_deg=np.max(abs(delta)),tilt_deg=real.rms(tilt),
           gyro=real.rms(x[:,7:10]-imu[:,3:6]),rate=real.rms(x[:,9]-imu[:,5]),
           xgyro=real.rms(x[:,7]-imu[:,3]),ygyro=real.rms(x[:,8]-imu[:,4]))

def compare(row,r,z,grid,on,off):
    stats=dict(row)
    for window,left,right in [('start',on,on+400*MS),('stop',off,off+400*MS),('whole',on,off+400*MS)]:
        sc=angles(row,r,z,grid,left,right)
        stats.update({window+'_w':sc['rate'],window+'_deg':sc['yaw_deg'],window+'_end':sc['end_deg'],
                      window+'_real':sc['real_deg'],window+'_sim':sc['sim_deg']})
    stats.update(tilt=sc['tilt_deg'],gyro=sc['gyro'])
    cmd_i=r['cmd_t'].searchsorted(on)
    sign=int(np.sign(r['cmd'][cmd_i,2]))
    require(r['cmd_t'][cmd_i]==on and sign!=0,'command')
    events=[]
    for name,point in [('on',on),('off',off),('rest',off)]:
        t,imu,x=imu_window(r,z,grid,point-15*MS,point+600*MS)
        a=detect(t,imu[:,5],point,sign,name)
        b=detect(t,x[:,9],point,sign,name)
        result=dict(**row,edge=name,cmd_ns=point,sign=sign)
        for k,val in [('board',a),('sim',b)]:
            for i,field in enumerate(('prev','first','confirmed')):result[k+'_'+field]=None if val is None else val[i]
        result.update(error_ms=b[1]-a[1] if a and b else None,
                      low_ms=b[0]-a[1] if a and b else None,high_ms=b[1]-a[0] if a and b else None)
        events.append(result)
    return stats,events

def feedback(row,a,r,z,grid,on,off):
    order=base.order(r['joint_names'],a['names'])
    def align(clock):
        t=r[clock]
        sl=slice(t.searchsorted(on),t.searchsorted(off))
        st=t[sl]
        require(st[0]-on<4*MS and off-st[-1]<4*MS and np.diff(st).max()<=4*MS,'joint support')
        return st,sl
    jt,j=align('send_ns')
    mt,m=align('raw_target_send_ns')
    state=sample(grid,z['history'],jt,STEP)
    target=sample(z['tick'],z['mit'],mt,20*MS)
    actual=r['raw_target'][m][:,order,:6]
    delta=target-actual
    pos=state[:,10:22]-r['q'][j][:,order[:12]]
    vel=state[:,26:]-r['dq'][j][:,order]
    axes=[]
    for i,k in enumerate(a['names']):
        axes.append(dict(**row,axis=k,q=real.rms(pos[:,i]) if i<12 else None,dq=real.rms(vel[:,i]),
            mit_q=real.rms(delta[:,i,0]) if i<12 else None,mit_v=real.rms(delta[:,i,1]),
            mit_tau=real.rms(delta[:,i,2]),mit_kp=real.rms(delta[:,i,3]),mit_kd=real.rms(delta[:,i,4])))
    return dict(leg=real.rms(pos),wheel=real.rms(vel[:,12:]),leg_v=real.rms(vel[:,:12]),
         worst_leg=max(x['q'] for x in axes[:12]),worst_wheel=max(x['dq'] for x in axes[12:]),
         mit_leg=real.rms(delta[:,:12,0]),mit_wheel=real.rms(delta[:,12:,1]),
         joint_frames=len(jt),mit_frames=len(mt)),axes
