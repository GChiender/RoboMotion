"""Simulate perturbations of the sensor mounting, then reconstruct angular momentum."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_frontier import yaw_run as r,yaw_patch
from s2r_frontier.yaw_score import td
from s2r_margin import gravity_score as a
from . import contact_force as f

CHECK='66f657b8144431f3dec5a3bcdf6a457e2fded745596fe338a4a1e2e180602ef9'
b,s,g=r.b,r.s,r.g
mj=b.mj
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_arrival/contact/plan.md'

def replay(job):
    o,out,e,prefix=job
    h,at,order,axis,par=prefix
    eng=s.world()
    eng.delay[:,0]=r.delays('full')
    original=g.wrench
    w=eng.world
    wire=[];data={};outcomes=[]
    def raw(m,d,j,up):
        z=original(m,d,j,up)
        if i>0 and d.time>.0215:return z
        c=d.contact[j]
        if m.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC or c.dim!=3 or not np.allclose(c.friction[:2],.7):
            raise ValueError('contact disk changed')
        force=np.empty(6)
        mj.mj_contactForce(m,d,j,force)
        body=m.geom_bodyid[c.geom2]
        joint=m.body_jntadr[body]
        if joint<0 or m.jnt_dofadr[joint] not in w.vi[-4:]:raise ValueError('wheel joint')
        v=force[:3]@c.frame.reshape(3,3)
        if max(abs(force[3:]))>1.e-10 or abs(v[2]-force[0])>1e-8:raise ValueError('non-planar contact')
        k=round(d.time/.0005)-1
        wire.append(np.r_[k,list(w.vi[-4:]).index(m.jnt_dofadr[joint]),c.pos-d.subtree_com[m.body('base_link').id],
                    c.pos-d.xanchor[joint],d.xaxis[joint],v,up])
        return z
    for i,delta in enumerate(f.grid()):
        pp=par.copy()
        pp[:2]+=delta
        yaw_patch.check(h,at)
        wire=[]
        with patch.object(g,'wrench',raw):
            z,meta,clip=r.f.forecast(eng,h,at,order,axis,400,pp,'plane_normal')
        for name,x in z.items():data[f'{i}_{name}']=x
        data['wire' if i==0 else f'{i}_wire']=np.array(wire)
        outcomes.append((i,pp,z,clip,meta))
    # Score only once all trajectories have been generated. Check full baseline tape.
    with np.load(o/'原厂策略闭环/制动力矩01'/f'Y{e}.npz')as v:
        for k,x in outcomes[0][2].items():
            np.testing.assert_array_equal(x,v['none_'+k][:len(x)])
    with np.load(o/r.GRAVITY/f'E{e}.npz')as u:
        ti=u['imu_ns'][1:-1]-at
        tj=u['state_ns'][2:-1]-at
        imu=u['imu_raw'][1:-1]
        j=u['state_raw'][2:-1]
        ref=np.c_[j[:,:12,0],j[:,12:,1]]
        assert len(imu)==41 and len(j)==100
        rows=[];axes=[]
        for i,pp,z,clip,meta in outcomes:
            H=r.gravity_run.observed(w.model,w,g.rotate(pp[4:]),g.rotate(pp[:2]),ti+at,imu,u['state_ns'],u['state_raw'][:,:,:2])
            if not i:np.testing.assert_array_equal(H,u['measured_H'])
            data[f'{i}_measH']=H
            dense=z['dense']
            pos=g.sample(td,np.c_[dense[:,10:22],dense[:,38:42]],tj)-ref
            gyro=g.sample(td,dense[:,7:10],ti[1:])-imu[1:,3:6]
            closure=abs((z['H'][1:]-z['H'][0]).sum(1)-z['loads'][:,:,2:].sum((1,2)).cumsum()*.0005).max()
            if closure>=.003:raise ValueError('momentum check')
            dr,dp=f.grid()[i]
            row=dict(event=e,idx=i,roll_delta=dr,pitch_delta=dp,closure=closure,clipped=clip,
                     height=meta['height'],first_contacts=int(z['contacts'][0]),**a.metric(gyro,pos))
            for k,name in [(4,'20'),(12,'60')]:
                dt=ti[k]-ti[0]
                sim=(g.sample(td,z['H'],np.array([dt]))[0]-z['H'][0]).sum()
                truth=(H[k]-H[0]).sum()
                row.update({'dt'+name:dt,'sim'+name:sim,'real'+name:truth,'gap'+name:abs(sim-truth)})
            for name,series in zip([*axis,'wx','wy','wz'],[*pos.T,*gyro.T],strict=True):
                axes.append(dict(event=e,idx=i,axis=name,rmse=s.rms(series),peak=abs(series).max()))
            for name,force in zip(axis[-4:],z['loads'].transpose(1,0,2)):
                row[name[:2]+'_ms']=yaw_patch.first_loaded(force[:,0])
                row[name[:2]+'_Ns']=force[:40,0].sum()*.0005
            rows.append(row)
    data['ti']=ti
    with (out/f'C{e}.npz').open('xb')as v:np.savez_compressed(v,**data)
    return rows,axes

def run(o,raw,out):
    out.mkdir()
    root=o/'原厂策略闭环/制动力矩01'
    sums=root/'SHA256SUMS'
    if r.sha(sums)!=CHECK:raise ValueError('archive')
    for line in sums.read_text().splitlines():
        sha,name=line.split('  ',1)
        if r.sha(root/name)!=sha:raise ValueError('file digest')
    prefixes,_,calibration=r.prepare(o,raw)
    with ProcessPoolExecutor(4)as pool:
        result=list(pool.map(replay,[(o,out,e,p) for e,p in prefixes.items()]))
    rows=[x for a,_ in result for x in a]
    assert len(rows)==68
    s.csv_out(out/'姿态扰动.csv',rows)
    s.csv_out(out/'逐轴.csv',[x for _,a in result for x in a])
    s.m.write(out/'输入.json',dict(raw=r.sha(raw),prefix=[z['prefix'] for z in calibration],plan=r.sha(PLAN),
        reference=CHECK,gravity=r.GRAVITY_SHA,codes={Path(m.__file__).name:r.sha(Path(m.__file__)) for m in [r,r.f,g,a,f,b,s,r.gravity_run,yaw_patch,sys.modules[__name__]]}))
    print(len(rows),'forecasts, max closure',max(x['closure']for x in rows))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
