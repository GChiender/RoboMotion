"""Independent measurement-frequency, original-frequency, and momentum diagnostics."""
import sys
from pathlib import Path
import numpy as np
from s2r_contactfit import settle as s
from s2r_contactfit.grid import score,rms
from . import gravity as g,gravity_solver as f,gravity_run as run
MS=1_000_000
METRICS=['wx','wy','wz','gyro','leg','wheel','max_leg','max_wheel','legacy','tilt','yaw']
MODES=(*f.MODES,*run.REPLAY)


def vec(x):return np.sqrt(np.mean(x*x,axis=0))


def metric(vel,pos):
    leg=pos[:,:12];wheel=pos[:,12:]
    return dict(wx=rms(vel[:,0]),wy=rms(vel[:,1]),wz=rms(vel[:,2]),gyro=rms(vel),
                leg=rms(leg),wheel=rms(wheel),
                max_leg=vec(leg).max(),max_wheel=vec(wheel).max())


def impulse(z,key,mode,ti,td,out):
    # Compare each side from the strict pre-trigger IMU sample through the same elapsed time.
    # Record the sub-0.1 ms phase offset rather than assign it to a new delay.
    H=z[mode+'_H']
    load=z[mode+'_loads']
    I=np.vstack((np.zeros(3),load[:,:,2:].sum(1).cumsum(0)*.0005))
    err=abs(I.sum(1)-(H-H[0]).sum(1)).max()
    s.require(err<.003,'angular impulse closure')
    elapsed=ti-ti[0]
    for n in (4,8,12,20,32,40):
        q=elapsed[n]
        if q>td[-1]:continue
        w=g.sample(td,H,np.array([q]))[0]-H[0]
        ix=g.sample(td,I,np.array([q]))[0]
        y=z['measured_H'][n]-z['measured_H'][0]
        r=z['raw_H'][n]-z['raw_H'][0]
        out.append(dict(**key,imu_count=n,ms=q/MS,start_offset=ti[0]/MS,
            measured=y.sum(),meas_body=y[0],meas_shape=y[1],uncorrected=r.sum(),
            simulated=w.sum(),sim_body=w[0],sim_shape=w[1],normal=ix[0],tangent=ix[1],
            spin=ix[2],closure=err))


def check_event(out,o,e,rows,axes,clocks,checks,curves,transfers):
    batch='D1' if e<=2 else 'D2'
    with np.load(out/('E%d.npz'%e))as z:z=dict(z)
    t=z['t']
    frames=s.read(o/'视觉/转向约束01'/batch/'逐侧.csv')
    cam=[a for a in frames if a['phase']=='tail' and int(a['event'])==e]
    imuref=np.array([float(a['imu'])for a in cam])
    video=np.array([float(a['angle'])for a in cam])
    s.require(len(cam)==2,'monitor')
    ti=z['imu_ns'][1:-1]-t[0]
    tj=z['state_ns'][2:-1]-t[0]
    r=z['imu_raw'][1:-1]
    actual=z['state_raw'][2:-1]
    y=np.column_stack([actual[:,:12,0],actual[:,12:,1]])
    s.require(0>ti[0]>-100000 and ti[1]>0 and tj[0]>0 and len(ti)==41 and len(tj)==100,'samples')
    td=np.arange(401,dtype=np.int64)*500000
    drv=g.derivative(ti,r[:,[9,6,7,8]])
    dr0=.5*(r[1:,3:6]+r[:-1,3:6])
    lag=z['prefix_state_board_ns'][-1]-t[0]
    ctrl=z['prefix_target_board_ns'][-1]-t[0]
    checks.append(dict(batch=batch,event=e,imu_age=-ti[0]/MS,joint_age=-lag/MS,mit_age=-ctrl/MS,
                  hz_i=1.e9/np.mean(np.diff(ti)),hz_j=1.e9/np.mean(np.diff(tj)),
                  raw_d=rms(drv-r[1:,3:6]),mid_d=rms(drv-dr0),
                  raw_z=rms(drv[:,2]-r[1:,5]),mid_z=rms(drv[:,2]-dr0[:,2]),
                  peak_gyro=np.max(abs(r[1:,3:6]))))
    for mode in MODES:
        key=dict(batch=batch,event=e,mode=mode)
        v=z[mode+'_dense'];j=np.column_stack((v[:,10:22],v[:,38:42]))
        w=g.sample(td,v[:,7:10],ti[1:]);joints=g.sample(td,j,tj)
        vel=w-r[1:,3:6];pos=joints-y
        labels=list(z['axis'])+['gyro_x','gyro_y','gyro_z']
        errs=[*pos.T,*vel.T]
        for k,(name,res) in enumerate(zip(labels,errs,strict=True)):
            axes.append(dict(**key,name=name,unit='rad' if k<12 else 'rad/s',n=len(res),
                             rmse=rms(res),peak=max(abs(res)),bias=np.mean(res)))
        vv=z[mode+'_coarse'];n=len(vv)
        windows=[]
        s.per_window(key,t[:n],z['st'][:n],z['imu'][:n],vv,windows,[],z['axis'])
        legacy=windows[0]
        angles=None if n==11 else s.prev.monitor(t,vv,cam)
        spin=legacy['gyro_z']
        row=dict(**key,**metric(vel,pos),legacy=score(legacy),tilt=legacy['tilt_rmse'],yaw=legacy['yaw_rmse'],
            legacy_x=legacy['gyro_x'],legacy_y=legacy['gyro_y'],legacy_z=spin,
            legacy_legs=legacy['leg_rmse'],legacy_wheels=legacy['wheel_rmse'],
            longer=score(windows[1])if len(windows)>1 else None,
            turn_mae=None if angles is None else np.mean(abs(imuref-angles)),
            camera_mae=None if angles is None else np.mean(abs(video-angles)))
        rows.append(row)
        impulse(z,key,mode,ti,td,transfers)
        # Same support between first and final observed pose (without time shift).
        sim_q=g.sample(td,v[:,3:7],ti[1:])
        d_sim=g.derivative(ti[1:],sim_q)
        clocks.append(dict(**key,clock='body_diff',n=len(d_sim),**metric(d_sim-drv[1:],pos)))
        for step in [1,2,4]:
            keep=slice(step-1,None,step)
            clocks.append(dict(**key,clock='every_'+str(step),n=len(vel[keep]),**metric(vel[keep],pos)))
        # Common central support for timing stress, diagnostic only, no shift in main score.
        for shift in (-10,-5,0,5,10):
            it=ti[1:]
            a=(it>=10*MS)&(it<=190*MS)
            b=(tj>=10*MS)&(tj<=190*MS)
            dv=g.sample(td,v[:,7:10],it[a]+shift*MS)-r[1:,3:6][a]
            dx=g.sample(td,j,tj[b]+shift*MS)-y[b]
            clocks.append(dict(**key,clock='offset_'+str(shift),n=len(dv),**metric(dv,dx)))
        if mode in ('base','plane_normal','plane_spin','plane_free'):
            for k in range(40):
                curves.append(dict(**key,ms=ti[k+1]/MS,
                    **{'real_'+a:r[k+1,3+ii] for ii,a in enumerate('xyz')},
                    **{'sim_'+a:w[k,ii] for ii,a in enumerate('xyz')},
                    **{'diff_'+a:drv[k,ii] for ii,a in enumerate('xyz')}))


def main(o,out):
    rows=[];axes=[];clocks=[];checks=[];traces=[];H=[]
    for e in range(1,5):check_event(out,o,e,rows,axes,clocks,checks,traces,H)
    averages=[]
    fields=[k for k in rows[0]if k not in ('batch','event','mode')]
    for batch in ['D1','D2']:
        for mode in MODES:
            part=[r for r in rows if r['mode']==mode and r['batch']==batch]
            s.require(len(part)==2,'block')
            agg={}
            for k in fields:
                vals=[r[k] for r in part if r[k] is not None]
                agg[k]=np.mean(vals)if vals else None
            averages.append(dict(batch=batch,mode=mode,**agg))
    for name,data in [('窗口',rows),('逐轴',axes),('时钟',clocks),('传感',checks),('逐帧',traces),('冲量',H),('分段',averages)]:
        s.csv_out(out/(name+'.csv'),data)
    print('rows',len(rows),len(axes),len(clocks),len(H))
    for r in averages:
        if r['mode']in ['base','plane_normal','plane','normal','plane_spin','plane_free']:
            print(r['batch'],r['mode'],np.round([r[k]for k in METRICS+['turn_mae','camera_mae','longer']],4))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
