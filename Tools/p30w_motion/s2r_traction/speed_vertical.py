"""Separate position-based check. Attitude shared, no specific force or qvel input."""
from pathlib import Path
import json,sys
import numpy as np
import mujoco as mj
from .speed import geom
from .speed_eval import b,write,sha
from s2r_transfer.gravity import rotate

WIDTH=(5,10,15,20,25)


def slope(t,h,width):
    win=np.lib.stride_tricks.sliding_window_view
    x=win(t,width)
    x=(x-x[:,-1:])*1e-9
    x-=x.mean(axis=1,keepdims=True)
    y=win(h,width)
    return np.r_[np.full(width-1,np.nan),(x*y).sum(1)/(x*x).sum(1)]


def estimate_height(m,q,att,expected):
    d=mj.MjData(m)
    ids=list(geom.ids(m))
    j=[m.joint(n).qposadr[0] for n in geom.NAMES]
    h=[]
    for row,a in zip(q,att):
        d.qpos[3:7]=a/np.linalg.norm(a)
        d.qpos[j]=row
        mj.mj_kinematics(m,d)
        u=d.geom_xmat[ids,8]
        h.append(d.geom_xpos[ids,2]-geom.RADIUS*np.sqrt(np.maximum(0.,1-u*u))-geom.HALF*abs(u))
    h=np.asarray(h)
    np.testing.assert_allclose(h-h.min(1,keepdims=True),expected,rtol=0,atol=1e-10)
    return -h.min(1)


def inspect(key,t,h,imu,center,truth,output):
    def rms(x):
        return float(np.sqrt(np.mean(x**2)))
    rows=[]
    rates={}
    good=center&(np.arange(len(t))>=max(WIDTH)-1)
    for width in WIDTH:
        v=slope(t,h,width)
        rates['w'+str(width)]=v
        def err(x):
            if truth is not None:return rms((x-truth)[good])
        rows.append(dict(source=key,width=width,n=int(sum(good)),imu_rms=rms(imu[good]),height_rms=rms(v[good]),
            diff=rms((imu-v)[good]),correlation=float(np.corrcoef(imu[good],v[good])[0,1]),
            zero_rmse=err(0.),imu_rmse=err(imu),height_rmse=err(v)))
    if key=='S1':
        best=min(rows,key=lambda r:r['height_rmse'])
        write(output/'width.json',dict(width=best['width'],script=sha(Path(__file__)),criterion='minimum S1 height_rmse'))
    with (output/(key+'.npz')).open('xb') as f:
        np.savez_compressed(f,t=t,mask=good,h=h,imu=imu,**rates)
    return rows


def run(src,sim,obs,lab,out):
    out.mkdir()
    m=b.model([1.,0.,1.,0.,0.],'sr9')[0].model
    rows=[]
    for g in (1,2):
        d=dict(np.load(sim/f'sim{g}.npz'))
        z=dict(np.load(obs/f'观测{g}.npz'))
        ii=d['imu_t'].searchsorted(z['imu_t'])
        jj=d['t'].searchsorted(z['t'])
        h=estimate_height(m,d['q'][jj],d['imu'][ii][:,[9,6,7,8]],z['gap'])
        rows+=inspect('S'+str(g),z['t'],h,z['leak'][:,2],z['center'],z['truth'][:,2],out)
    for k in json.loads((src/'inputs.json').read_text())['data']:
        d=b.load(src,k)
        z=dict(np.load(lab/(k+'.npz')))
        ii=d['tu'].searchsorted(z['imu_t'])
        q=rotate(d['imu'][ii,6:],d['R'].T)[:,[3,0,1,2]]
        h=estimate_height(m,d['state'][:,:,0],q,z['gap'])
        rows+=inspect(k,z['t'],h,z['leak'][:,2],np.ones(len(h),bool),None,out)
    b.csv_out(out/'高度变化.csv',rows)
    width=json.loads((out/'width.json').read_text())['width']
    for r in rows:
        if r['width']==width:print(r)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
