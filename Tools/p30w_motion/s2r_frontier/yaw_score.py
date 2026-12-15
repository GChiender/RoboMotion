"""Post-run evidence checks. Raw streams are read for scoring and proxies, never fed back."""
import sys
from pathlib import Path
import numpy as np

from s2r_contactfit import settle as s
from s2r_margin import gravity as g,gravity_score as a,gravity_run as old
from s2r_rgb import contact
from . import yaw_patch as y,yaw_run as r

td=np.arange(401,dtype=np.int64)*500000


def proxy(event,raw,at,par,z,w,rows):
    # Inference via three pre-existing contact proxy definitions. No measured contact labels.
    j=raw['state_board_ns'].searchsorted(at)
    ix=slice(j,j+100)
    stamp=raw['state_board_ns'][ix]
    np.testing.assert_array_equal(stamp,z['state_ns'][2:-1])
    idx=contact.prior(raw['imu_board_ns'],stamp,10_000_000)
    it=contact.prior(raw['target_board_ns'],stamp,4_000_000)
    u=raw['target'][it,:,:6]
    q=raw['state'][ix];v=raw['imu'][idx]
    s.require(np.all(q[:,:,5]==4096) and not q[:,:,6].any(),'health')
    s.require(contact.NAMES==list(raw['joint_names']),'axes')
    B,S=g.rotate(par[:2]),g.rotate(par[4:])
    ori=[];rot=[]
    for frame in v:
        vq=frame[[9,6,7,8]]
        qt,omega=g.mo(vq/np.linalg.norm(vq),frame[3:6],B,S,False)
        ori.append(qt);rot.append(omega)
    w.model.opt.gravity[:]=S.T@w.model.opt.gravity
    signals=dict(q=q[:,:,0],v=q[:,:,1],effort=q[:,:,2],mit=u,attitude=np.array(ori),omega=np.array(rot))
    geom=contact.geometry(w.model,signals)
    check=contact.combine(geom,dict(gap=.0005,balance=85.,command=85.))
    for i,t in enumerate(stamp-at):
        for j,leg in enumerate(contact.LEGS):
            rows.append(dict(event=event,ms=t*1.e-6,leg=leg,relative_mm=1000*geom['gap'][i,j],
                 effort_N=geom['balance'][i,j],MIT_N=geom['command'][i,j],agreement=check['agreement'][i,j]))


def assess(event,o,raw,folder,tables):
    root=o/r.GRAVITY
    batch='D1'if event<=2 else 'D2'
    with np.load(root/f'E{event}.npz')as f:z=dict(f)
    with np.load(folder/f'Y{event}.npz')as f:pred=dict(f)
    with np.load(root/f'F{event}.npz')as f:
        for name in ('dense','coarse','commands','tape','contacts','loads','H'):
            previous=f['plane_normal_'+name]
            np.testing.assert_array_equal(previous,pred['none_'+name][:len(previous)])
    t=z['t'];at=t[0];ti=z['imu_ns'][1:-1]-at
    tj=z['state_ns'][2:-1]-at
    px=z['state_raw'][2:-1]
    real=np.c_[px[:,:12,0],px[:,12:,1]]
    ir=z['imu_raw'][2:-1,3:6]
    cam=[v for v in s.read(o/'视觉/转向约束01'/batch/'逐侧.csv')if v['phase']=='tail'and int(v['event'])==event]
    s.require(len(cam)==2 and len(ir)==40 and len(px)==100,'coverage')
    w=s.world().world
    proxy(event,raw,at,z['par'],z,w,tables['实测支撑代理'])
    m=w.model
    indexes=list(contact.ids(m))
    mu=m.geom_friction[indexes,0]
    s.require(np.all(mu==.7) and m.geom_friction[0,0]<=.7,'contact material')
    H=old.observed(m,w,g.rotate(z['par'][4:]),g.rotate(z['par'][:2]),ti+at,z['imu_raw'][1:-1],
        z['state_ns'],z['state_raw'][:,:,:2])
    np.testing.assert_array_equal(H,z['measured_H'])
    j=raw['target_board_ns'].searchsorted(at+np.arange(5)*20_000_000+4_000_000,side='right')-1
    order=[list(raw['joint_names']).index(x)for x in z['axis']]
    mit=raw['target'][j][:,order[:12],0]
    for key in r.PRELOAD:
        info=dict(event=event,batch=batch,mode=key)
        values={name:pred[key+'_'+name]for name in ('dense','coarse','commands','loads','H')}
        dense=values['dense']
        err=g.sample(td,dense[:,7:10],ti[1:])-ir
        pos=g.sample(td,np.c_[dense[:,10:22],dense[:,38:42]],tj)-real
        h=values['H'];loads=values['loads']
        moments=(h-h[0]).sum(1)
        closure=abs(moments[1:]-loads[:,:,2:].sum((1,2)).cumsum()*.0005).max()
        s.require(closure<.003,'impulse closure')
        angles=s.prev.monitor(t,values['coarse'][:len(t)],cam)
        meas=np.array([float(v['imu'])for v in cam])
        rgb=np.array([float(v['angle'])for v in cam])
        du=values['commands'][:5,:12,0]-mit
        it=ti[12]-ti[0]
        changes=g.sample(td,h,np.array([it]))[0]-h[0]
        reference=H[12]-H[0]
        tables['事件'].append(dict(**info,**a.metric(err,pos),closure=closure,
              initial_mit=s.rms(du[0]),mit=s.rms(du),mit_hip=s.rms(du[:,:4]),
              sim60=changes.sum(),real60=reference.sum(),gap60=abs(changes.sum()-reference.sum()),
              yaw20=s.rms(err[:4,2]),yaw60=s.rms(err[:12,2]),yaw_after=s.rms(err[12:,2]),
              turn_deg=angles.mean(),imu_deg=meas.mean(),cam_deg=rgb.mean(),
              imu_mae=np.mean(abs(angles-meas)),cam_mae=np.mean(abs(angles-rgb))))
        for name,x in zip([*z['axis'],'wx','wy','wz'],[*pos.T,*err.T],strict=True):
            tables['逐轴'].append(dict(**info,axis=name,n=len(x),rmse=s.rms(x),peak=max(abs(x)),bias=x.mean()))
        for j in (1,2,4,8,12,16,20,24,28,32,36,39):
            dt=ti[j]-ti[0]
            w=g.sample(td,h,np.array([dt]))[0]-h[0]
            q=H[j]-H[0]
            ell=y.impulse(loads,dt*1e-6)
            if j in (4,8,12):
                normal=ell[:,0].sum()
                gap=abs(w.sum()-q.sum())
                tables['扭转预算'].append(dict(**info,ms=dt*1.e-6,count=j,load_Ns=normal,
                    imu=q.sum(),sim=w.sum(),missing=gap,needed_radius_mm=1000*gap/(normal*.7),
                    half_width_budget=y.budget(normal,contact.HALF,.7),
                    radius_budget=y.budget(normal,contact.RADIUS,.7),
                    FR_RL_fraction=(ell[1,0]+ell[2,0])/normal))
            tables['累积'].append(dict(**info,count=j,ms=dt*1.e-6,real=q.sum(),real_body=q[0],
                  real_shape=q[1],sim=w.sum(),sim_body=w[0],sim_shape=w[1],gap=w.sum()-q.sum(),
                  normal=ell[:,2].sum(),tangent=ell[:,3].sum(),spin=ell[:,4].sum()))
        for j,leg in enumerate(z['axis'][-4:]):
            force=loads[:,j,0]
            a20=y.impulse(loads,20)[j]
            a60=y.impulse(loads,it*1.e-6)[j]
            tables['轮地冲量'].append(dict(**info,leg=leg[:2],first_ms=y.first_loaded(force),
                    normal20=a20[0],yaw20=a20[2:].sum(),normal60=a60[0],tangent60=a60[1],
                    yaw60=a60[2:].sum(),duration60_ms=(force[:120]>=35).sum()*.5))


def main(o,source,folder):
    s.require(r.sha(source)==old.SOURCE,'raw digest')
    tables={k:[]for k in ('事件','逐轴','累积','轮地冲量','实测支撑代理','分段','扭转预算')}
    with np.load(source)as f:
        raw={k:f[k]for k in ('imu','state','target','joint_names','imu_board_ns','target_board_ns','state_board_ns')}
    for e in range(1,5):assess(e,o,raw,folder,tables)
    for batch in ('D1','D2'):
        for mode in r.PRELOAD:
            rows=[x for x in tables['事件']if x['batch']==batch and x['mode']==mode]
            s.require(len(rows)==2,'pair')
            avg={k:np.mean([x[k]for x in rows])for k in ('mit','gyro','wz','wheel','leg','gap60','imu_mae','cam_mae')}
            tables['分段'].append(dict(batch=batch,mode=mode,**avg))
            print(batch,mode,np.round(list(avg.values()),4))
    for k,v in tables.items():s.csv_out(folder/(k+'.csv'),v)
    s.m.write(folder/'评分依据.json',dict(code={p.name:r.sha(p)for p in
           [Path(m.__file__)for m in (contact,old,a,r)]+[Path(__file__)]},
           budget=r.sha(r.PLAN.with_name('budget.md')),
           cameras={d:r.sha(o/'视觉/转向约束01'/d/'逐侧.csv')for d in ('D1','D2')},
           sizes={k:len(v)for k,v in tables.items()}))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
