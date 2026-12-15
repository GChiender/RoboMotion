"""Post-hoc centre ray checks and exact clearance of observed chord segments."""
from math import sin,cos,remainder,pi
import numpy as np
from s2r_impact import spacing
from s2r_sentinel.audit import line
from s2r_jointloop import sight
from s2r_rgb.inputs import require


def margin(x,cells):
    p=x[:-1,:2]
    q=x[1:,:2]
    d=q-p
    dd=np.sum(d*d,axis=1)
    best=np.inf
    for l,b,r,t,_ in cells:
        mn=np.array([l,b])
        mx=np.array([r,t])
        distances=np.maximum(0,np.maximum(mn-x[:,:2],x[:,:2]-mx))
        best=min(best,np.min(np.linalg.norm(distances,axis=1)))
        if best==0:return 0.
        # Endpoints outside with a through segment, including a tangent boundary.
        lower=np.zeros(len(d))
        upper=np.ones(len(d))
        for i in (0,1):
            nz=d[:,i]!=0.
            lower[~nz&((p[:,i]<mn[i])|(p[:,i]>mx[i]))]=2.
            a=(mn[i]-p[nz,i])/d[nz,i]
            z=(mx[i]-p[nz,i])/d[nz,i]
            lower[nz]=np.maximum(lower[nz],np.minimum(a,z))
            upper[nz]=np.minimum(upper[nz],np.maximum(a,z))
        if (lower<=upper).any():return 0.
        for a in ((l,b),(r,b),(r,t),(l,t)):
            v=a-p
            u=np.sum(v*d,axis=1)
            ix=(u>0)&(u<dd)
            if ix.any():best=min(best,np.linalg.norm(v[ix]-d[ix]*(u[ix]/dd[ix])[:,None],axis=1).min())
    return float(best)


def origin(p,j):
    z=.30*(1-2*j)
    return p[0]+z*cos(p[2]),p[1]+z*sin(p[2])


def verify(root,site,spec,c,ticks):
    walls=spec['boxes']
    raw=seen=range_blocked=rgb_blocked=0
    for r in ticks:
        if r['t']%40 or not r['range_raw']:continue
        raw+=1
        range_blocked+=int(not line(walls,(r['x'],r['y']),(r['person_x'],r['person_y'])))
    poses=[(r['x'],r['y'],r['heading']) for r in ticks]
    f=root/'mask/alert'/(site+'-rgb.npz')
    with np.load(f) as z:
        clock=z['clock'];rgb=z['rgb']
    X,Y,present=spacing.world(c,clock[:,0]-clock[:,1]*4-c['at'])
    for idx,(t,j,_,flag) in enumerate(clock):
        if not present[idx]:
            require(flag==0,'empty image')
            continue
        i=t//20
        x,y,h=poses[i]
        if j:
            a,b,v=poses[i-1]
            x,y,h=a+.8*(x-a),b+.8*(y-b),v+.8*remainder(h-v,2*pi)
        point=X[idx],Y[idx]
        frame=sight.image((x,y,h),point,int(j),False)
        require(np.array_equal(np.asarray(frame),rgb[idx]),'RGB pose')
        if flag:
            seen+=1
            rgb_blocked+=int(not line(walls,origin((x,y,h),j),point))
    return dict(range_returns=raw,blocked_returns=range_blocked,visible_frames=seen,blocked_images=rgb_blocked,
                optical_consistency=int(not (range_blocked or rgb_blocked)))
