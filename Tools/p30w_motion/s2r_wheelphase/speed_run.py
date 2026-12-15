"""Audit human-operated motion against frozen SR9 and independent simulated body state."""
import sys,os,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import mujoco
from s2r_hipphase.plant_run import (rec,plant,digest,AXES,OLD,STEP,read,dump,put,sha,
   PURE,LEGS,normals,need,ROOT)
from s2r_transfer.sessions import URDF,SHA
from s2r_stride.slip_replay import kinematics
from s2r_pivot.grip_math import imugrid
from s2r_traction.speed import anchor,inertial,rotate
from s2r_station.lateral_math import held
from .speed_math import MS,mean,hypotheses,integral,heading,block
HERE=ROOT/'unit_tests/task_p30w_s2r_wheelphase/speed'
LAST=ROOT/'unit_tests/task_p30w_s2r_hipphase'
PIN='df6778e240f4b5fa5b17ba48eeea8dcfbe0ccdf19cbe06cbfb4ca89e42943a77'

def capture(name,r,a,t):
    clock=a['t'][0]+np.arange(len(a['t'])*40)*STEP
    k=clock.searchsorted(t,'right')-1
    need(k[0]>=0 and np.diff(k).min()>0 and (t-clock[k]).max()<STEP,'board alignment')
    use=np.zeros(len(clock),bool)
    use[k]=True
    v=np.empty((len(clock),2))
    f=np.full((len(clock),4),np.nan)
    class Tap(plant.Monitor):
        def setup(self,runner,seed,branch):
            result=super().setup(runner,seed,branch)
            ids=rec.sim.verify_model(runner.world.model,AXES)
            self.lookup={int(gid):i for i,gid in enumerate(ids)}
            need(runner.world.model.opt.integrator==mujoco.mjtIntegrator.mjINT_EULER,'integrator')
            return result
        def step(self,m,d):
            if not self.ready:return super().step(m,d)
            i=self.i
            v[i]=d.qvel[:2]
            super().step(m,d)
            if use[i]:
                f[i]=normals(m,d,self.lookup)
                need(abs(f[i].sum()-d.qfrc_constraint[2])<1e-5,'support')
    with patch.object(plant,'Monitor',Tap):z,state,seed=plant.predict(name,r,a,set())
    h=z['history']
    ref=next(x for x in read(OLD) if x['clip']==name)
    need(digest(h,z['mit'])==ref['forecast'],'SR9 against frozen reference')
    # Euler updates velocity before the free-root translation, position diff matches next velocity.
    np.testing.assert_allclose(np.diff(h[:,:2],axis=0)/.0005,v[1:],atol=1e-9,rtol=0)
    need(np.isfinite(f[k]).all() and seed<clock[0],'snapshot')
    return state['world'],ref,h[k],v[k],f[k],clock[k]

def observations(r,order,on,off):
    jt=r['send_ns']
    sel=slice(*jt.searchsorted([on-40*MS,off]))
    t=jt[sel]
    it,imu=r['raw_imu_send_ns'],r['raw_imu'].astype(float)
    pre=anchor(it,imu,jt,r['state'],on)
    need(pre==on-100*MS,'bias prefix')
    ac,bias=inertial(it,imu,pre)
    gyro,quat=imugrid(t,it,imu)
    v=r['dq'][sel][:,order]
    q=r['q'][sel][:,order]
    x=np.column_stack([np.zeros((len(t),3)),quat[:,[3,0,1,2]],gyro,q,v])
    need(np.isfinite(x).all() and not r['state'][sel,:,6].any(),'encoder')
    return t,x,ac,bias,it

def collect(clip):
    name,on,off,r,a,perm,gaps,_=clip
    need(tuple(a['names'])==AXES,'order')
    t,x,ac,bias,it=observations(r,perm,on,off)
    w,ref,y,v,load,ts=capture(name,r,a,t)
    need((int(ref['on']),int(ref['off']))==(on,off),'pulse')
    truth=load>10.
    real,k,err=kinematics(w,a['names'],x)
    geom,u,err2=kinematics(w,a['names'],y)
    fk,lo,d=hypotheses(real,k)
    sy,lo_s,ds=hypotheses(geom,u)
    # Observation sensitivity checks. Both use the same IMU and unchanged wheel dq.
    jj=r['send_ns'].searchsorted(t)
    c=x.copy()
    span=(r['send_ns'][jj+10]-r['send_ns'][jj-10])*1.e-9
    need(np.all((span>.035)&(span<.045)),'difference interval')
    c[:,26:38]=(r['q'][jj+10][:,perm[:12]].astype(float)-r['q'][jj-10][:,perm[:12]])/span[:,None]
    other_h,fd,err3=kinematics(w,a['names'],c)
    np.testing.assert_allclose(other_h,real,atol=1e-12,rtol=0)
    s=r['send_ns'].searchsorted([on-700*MS,on-100*MS])
    jt=r['send_ns'][s[0]:s[1]]
    g,q0=imugrid(jt,it,r['raw_imu'].astype(float))
    prefix=np.column_stack([np.zeros((len(jt),3)),q0[:,[3,0,1,2]],g,
        r['q'][s[0]:s[1]][:,perm],r['dq'][s[0]:s[1]][:,perm]])
    static,_,err4=kinematics(w,a['names'],prefix)
    offset=np.median(static,0)
    fk_fd=hypotheses(real,fd)[0]
    fk_z=hypotheses(real-offset,k)[0]
    extras={f'{tag}_{method}':data[method] for tag,data in [('fd',fk_fd),('leveled',fk_z)]
                  for method in (['low','two'] if tag=='leveled' else ['mid','low','two','pair'])}
    sy['loaded']=mean(u['edge'],truth)
    sy['weighted']=mean(u['edge'],load)
    acc={ms:integral(it,ac[:,:2],t+ms*MS) for ms in (-10,0,10)}
    info=dict(clip=name,on=on,off=off,kind=ref['kind'],real_n=int((t>=on).sum()),raw_gaps_ms=gaps,
          bias=bias.tolist(),prefix_end=on-100*MS,sr9=ref['forecast'],static_mm=((offset-offset.min())*1e3).tolist(),fk_m_s=max(err,err2,err3,err4),truth=digest(ts,v,load))
    return dict(t=t,x=x,y=y,v=v,load=load,ts=ts,truth=truth,real=real,geom=geom,fk=fk,sy=sy,
                extras=extras,lo=lo,lo_s=lo_s,d=d,ds=ds,acc=acc,info=info)

def process(clip):
    from .speed_tables import tables
    result=collect(clip)
    stats=tables(**result)
    print(clip[0],*[len(s) for s in stats],flush=True)
    return result['info'],stats

def main(out):
    need(HERE.resolve()==out.parent and not out.exists() and Path(os.environ['TMPDIR']).resolve()==HERE,'local only')
    need(sha(LAST/'SHA256SUMS')==PIN and sha(URDF)==SHA,'identity')
    jobs,files=rec.records()
    clips=[rec.extract(*j) for j in jobs]
    need(len(clips)==8 and {c[0] for c in clips}==set(rec.NAMES),'coverage')
    with ProcessPoolExecutor(5,mp_context=get_context('fork')) as pool:items=list(pool.map(process,clips))
    with TemporaryDirectory(dir=HERE) as tmp:
        p=Path(tmp)/'result'
        p.mkdir()
        for k,name in enumerate(['速度','支撑','增量','逐窗','抽样']):
            dump(p/(name+'.csv'),[r for info,stats in items for r in stats[k]])
        put(p/'来源.json',dict(urdf=SHA,manifest=PIN,files=files,clips=[r[0] for r in items],
          sr9_csv=sha(OLD),mujoco=mujoco.__version__,numpy=np.__version__,
          code={f.name:sha(f) for f in [HERE/'plan.md',*sorted(Path(__file__).parent.glob('speed*.py'))]}))
        p.rename(out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
