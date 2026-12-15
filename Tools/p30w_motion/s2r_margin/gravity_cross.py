"""Causal factorial of initial condition and the prior frozen rolling-axle delay."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_contactfit import settle as s
from s2r_horizon.drive import delays
from . import gravity as g,gravity_solver as f,gravity_score as a


def run(job):
    src,o,dest,e=job
    with np.load(src/('E%d.npz'%e))as z:z=dict(z)
    batch='D1'if e<=2 else 'D2'
    t=z['t'];at=int(t[0]);n=40*(len(t)-1)
    x=z['state_raw'][2:-1]
    y=np.c_[x[:,:12,0],x[:,12:,1]]
    ti=z['imu_ns'][2:-1]-at
    tj=z['state_ns'][2:-1]-at
    td=np.arange(401,dtype=np.int64)*500000
    r=z['imu_raw'][2:-1,3:6]
    h={k[7:]:v for k,v in z.items()if k.startswith('prefix_')}
    names=list(z['axis'])
    order=np.array([['FL','RL','FR','RR'].index(name[:2])*4+i//4 for i,name in enumerate(names)])
    frames=s.read(o/'视觉/转向约束01'/batch/'逐侧.csv')
    cam=[q for q in frames if q['phase']=='tail' and int(q['event'])==e]
    eng=s.world()
    u=eng.delay[:,0].copy()
    d=delays('full')
    s.require(np.array_equal(d[:12],u[:12]) and np.array_equal(d[12:],np.full(4,11)),'clock')
    out=[];data={};axes=[]
    for mode in ['base','plane_normal','plane_spin']:
        for k in [0,11]:
            eng.delay[:,0]=d if k else u
            v,meta,clip=f.forecast(eng,h,at,order,names,n,z['par'],mode)
            for key,m in v.items():
                if k:data[mode+'_'+key]=m
                else:np.testing.assert_array_equal(m,z[mode+'_'+key])
            p=v['dense']
            vel=g.sample(td,p[:,7:10],ti)-r
            pos=g.sample(td,np.c_[p[:,10:22],p[:,38:42]],tj)-y
            ident=dict(batch=batch,event=e,mode=mode,delay_ms=.5*k)
            angles=s.prev.monitor(t,v['coarse'],cam)
            legacy=[]
            s.per_window({},t,z['st'],z['imu'],v['coarse'],legacy,[],names)
            for name,err in zip(names,pos.T,strict=True):
                axes.append(dict(**ident,axis=name,rmse=s.rms(err)))
            out.append(dict(**ident,**a.metric(vel,pos),first=s.rms(pos[:10,12:]),late=s.rms(pos[10:,12:]),
                    fraction=np.sum(pos[:10,12:]**2)/np.sum(pos[:,12:]**2),
                    legacy=a.score(legacy[0]),one_second=a.score(legacy[1])if len(legacy)>1 else None,
                    yaw=legacy[0]['yaw_rmse'],tilt=legacy[0]['tilt_rmse'],legacy_wheel=legacy[0]['wheel_rmse'],
                    turn_mae=np.mean(abs(angles-[float(q['imu'])for q in cam])),
                    camera_mae=np.mean(abs(angles-[float(q['angle'])for q in cam])),
                    **{'phase%d'%j:s.rms(pos[j::10,12:])for j in range(10)},**s.hazard(v['coarse'],clip)))
    with (dest/('F%d.npz'%e)).open('xb')as stream:np.savez_compressed(stream,**data)
    return out,axes


def main(src,o,dest):
    with ProcessPoolExecutor(4) as p:rows=list(p.map(run,[(src,o,dest,e)for e in range(1,5)]))
    for k,tag in enumerate(['轮时序','轮时序逐轴']):
        s.csv_out(dest/(tag+'.csv'),[v for r in rows for v in r[k]])
    for batch in ['D1','D2']:
        for mode in ['base','plane_normal','plane_spin']:
            for d in [0,5.5]:
                panel=[r for pair in rows for r in pair[0] if r['batch']==batch and r['delay_ms']==d and r['mode']==mode]
                print(batch,mode,d,np.round([np.mean([r[k]for r in panel])for k in ('wx','wy','wz','gyro','leg','wheel','first','late','fraction','legacy','turn_mae','camera_mae')],4))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
