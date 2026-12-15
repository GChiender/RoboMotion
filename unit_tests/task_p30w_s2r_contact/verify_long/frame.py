"""Sensitivity to applying the MIT-replay observation convention to already integrated policy states."""
from pathlib import Path
import numpy as np,json,sys
base,raw,dest=map(Path,sys.argv[1:])
d=dict(np.load(raw))
R=np.load(base/'转向输入/D1L.npz')['R']


def matrix(q):
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.stack([
        np.c_[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
        np.c_[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
        np.c_[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]
    ],axis=1)


def assess(Z,rot):
    t=Z['board']
    tt=d['imu_board_ns']
    ii=np.searchsorted(tt,t+1)-1
    ref=d['imu'][ii]
    m=matrix(Z['sim'][:,3:7])@rot
    r=matrix(ref[:,[9,6,7,8]])
    r_all=matrix(d['imu'][:,[9,6,7,8]])
    heading=lambda x:np.unwrap(np.arctan2(x[:,1,0],x[:,0,0]))
    gyro=(Z['sim'][:,7:10]@rot-ref[:,3:6])
    g=np.mean(gyro**2,axis=0)**.5
    a=heading(m)
    b=np.interp(t-t[0],tt-t[0],heading(r_all))
    yaw=np.rad2deg(a-a[0]-b+b[0])
    err=np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',m[:,2],r[:,2]),-1.,1.)))
    return [float(np.mean(yaw*yaw)**.5),float(np.mean(err*err)**.5),float(max(g))]

records=[]
for folder in ('整段核验','整段辨识','整机迁移'):
    p=base/folder
    rows=json.loads((p/('scores.json' if folder=='整机迁移' else 'policy.json')).read_text())
    for r in rows:
        z=dict(np.load(p/r['file']))
        q=assess(z,np.eye(3))
        np.testing.assert_allclose(q,[r['yaw_rmse_deg'],r['tilt_error_deg'],max(r['gyro_xyz_rmse'])],rtol=0,atol=1e-9)
        records.append(dict(file=r['file'],original=q,as_sensor=assess(z,R)))
for r in records[:8]:print(r['file'],np.round(r['original'],4),np.round(r['as_sensor'],4))
print('max absolute delta',np.abs(np.array([r['original'] for r in records])-np.array([r['as_sensor'] for r in records])).max(axis=0))
(dest/'frame.json').write_text(json.dumps(dict(columns=['yaw_rmse_deg','tilt_rmse_deg','worst_gyro_rmse_rad_s'],records=records),indent=2))
