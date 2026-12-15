"""Independent geometric arrival veto. Inputs contain no robot state truth or surface IDs."""
import math
from numbers import Integral
import numpy as np

WIDTH=193
FOCAL=(WIDTH-1)*.5/math.tan(math.radians(55))
AXIS=np.array([1.,-1.])[:,None]
SLOPES=(np.arange(WIDTH)-WIDTH//2)/FOCAL
OFFSET=.25
MAX_D=8.
CALIBRATION='virtual-horizontal-dual-v1'
MAX_AGE=150


def borders(scene):
    """normal-axis, coordinate, span bounds, free-side sign, top height"""
    w,h=scene['size']
    out=[[0,0,0,h,1,2.5],[0,w,0,h,-1,2.5],[1,0,0,w,1,2.5],[1,h,0,w,-1,2.5]]
    for x,y,u,v,z in scene['boxes']:
        if not (0<=x<u<=w and 0<=y<v<=h and z>0):raise ValueError('invalid mapped box')
        out.extend([[0,x,y,v,-1,z],[0,u,y,v,1,z],[1,y,x,u,-1,z],[1,v,x,u,1,z]])
    edges=np.array(out,dtype=float)
    if min(w,h)<=0 or not np.isfinite(edges).all():raise ValueError('invalid scene')
    return edges


def wrap(x):return math.remainder(float(x),2*math.pi)


class GeometryGate:
    """Local alignment only. No gate output authorizes or corrects movement on its own."""
    def __init__(self,scene):
        faces=borders(scene)
        self.axis=faces[:,0].astype(int)
        self.coord,self.lo,self.hi,self.sign=faces[:,1:5].T

    def check(self,now_ms,frame,prior_xyyaw,goal_xyyaw):
        r=dict(allow=False,reason='invalid',age_ms=None,xy_m=None,yaw_rad=None,error_m=None,error_deg=None,
             conflict=True,safe_to_continue=False,prior_delta_m=None,prior_delta_deg=None,
             valid_points=0,inliers=0,x_support=0,y_support=0,position_pad_m=None,yaw_pad_deg=None,
             residual_mm=None,weakness=None)
        def reject(reason):
            r['reason']=reason
            return r
        if not isinstance(frame,dict) or frame.get('calibration')!=CALIBRATION:return reject('bad_frame')
        at=frame.get('stamp_ms')
        if not all(isinstance(t,Integral) and not isinstance(t,bool) for t in (now_ms,at)):
            return reject('bad_clock')
        age=int(now_ms)-int(at)
        r['age_ms']=age
        if age<0:return reject('future')
        if age>MAX_AGE:return reject('stale')
        try:
            z=np.asarray(frame.get('depth_mm'),dtype=float)
            prior=np.asarray(prior_xyyaw,dtype=float)
            goal=np.asarray(goal_xyyaw,dtype=float)
        except (TypeError,ValueError,OverflowError):return reject('bad_data')
        if (z.shape!=(2,WIDTH) or not np.isfinite(z).all() or
            not np.all((z==0)|((z>=200)&(z<=1000*MAX_D))) or not np.all(z==np.rint(z))):
            return reject('bad_depth')
        if (prior.shape!=(3,) or goal.shape!=(3,) or not np.isfinite([prior,goal]).all()
            or np.max(np.abs([prior,goal]))>1.e4):return reject('bad_pose')
        cam,col=np.nonzero(z)
        n=len(cam)
        r['valid_points']=n
        if n<32:return reject('sparse')
        side=AXIS[cam,0]
        depth=z[cam,col]/1000.
        px=(depth+OFFSET)*side
        py=SLOPES[col]*side*depth
        rng=np.hypot(depth,py)
        sigma=.002+.0003*depth**2
        current=prior.copy()
        face=self.axis
        coord=self.coord
        for j in range(9):
            c,s=math.cos(current[2]),math.sin(current[2])
            rot=np.stack([c*px-s*py,s*px+c*py],axis=1)
            unit=(rot-side[:,None]*OFFSET*np.array([c,s]))/rng[:,None]
            world=current+np.zeros(3)
            xy=rot+world[:2]
            # Local point-to-plane ICP with finite-span, front-facing correspondences.
            res=xy[:,face]-coord
            along=xy[:,1-face]
            allowed=((along>=self.lo+.02)&(along<=self.hi-.02)&(unit[:,face]*self.sign<-.20))
            cost=np.where(allowed,abs(res),np.inf)
            k=cost.argmin(1)
            i=np.arange(n)
            d=res[i,k]
            limit=np.maximum(4.*sigma,.022) if j>=4 else np.maximum(4.*sigma,(.26,.20,.12,.07)[j])
            keep=cost[i,k]<limit
            axes=face[k[keep]]
            count=len(axes)
            nx=int((axes==0).sum());ny=count-nx
            r.update(inliers=count,x_support=nx,y_support=ny)
            if count<32 or min(nx,ny)<8:return reject('degenerate')
            if j>=4 and count<.60*n:return reject('poor_support')
            deriv=np.where(axes==0,-rot[keep,1],rot[keep,0])
            design=np.column_stack([1-axes,axes,deriv])
            residual=d[keep]
            sd=sigma[keep]
            weight=1./sd**2*np.minimum(1.,2.5*sd/np.maximum(1e-10,abs(residual)))
            hess=(design.T*weight)@design
            try:cov=np.linalg.inv(hess)
            except np.linalg.LinAlgError:return reject('degenerate')
            if not np.isfinite(cov).all() or np.min(np.diag(cov))<=0:return reject('degenerate')
            step=-(cov @ (design.T@(residual*weight)))
            current+=step
            if not np.isfinite(current).all() or np.linalg.norm(current[:2]-prior[:2])>.18 or abs(current[2]-prior[2])>.10:
                return reject('outside_basin')
            if j>=4 and np.linalg.norm(step)<.00001:break
        if np.linalg.norm(step)>.002:return reject('unstable_fit')
        xy_std=math.sqrt(cov[0,0]+cov[1,1])
        yaw_std=math.sqrt(cov[2,2])
        rms=float(np.sqrt(np.mean(residual**2)))
        r.update(residual_mm=rms*1000.,weakness=float(np.linalg.cond(hess)))
        if xy_std>.006 or yaw_std>.004 or r['weakness']>5000:return reject('weak_geometry')
        if rms>.024:return reject('large_residual')
        position=math.dist(current[:2],goal[:2])
        angle=abs(math.degrees(wrap(current[2]-goal[2])))
        delta=math.dist(current[:2],prior[:2])
        dh=abs(math.degrees(wrap(current[2]-prior[2])))
        # Delay budget applies only when the independent 0.5 s standstill condition holds.
        pad=.002+3.*xy_std+age*.00001
        angular=.04+math.degrees(3.*yaw_std+age*.00005)
        allowed=bool(position+pad<=.08 and angle+angular<=5.)
        conflict=bool(delta>.02 or dh>1.)
        r.update(allow=allowed,reason='geometry_ok' if allowed else 'outside_arrival',
           xy_m=current[:2].tolist(),yaw_rad=wrap(current[2]),error_m=position,error_deg=angle,
           prior_delta_m=delta,prior_delta_deg=dh,conflict=conflict,safe_to_continue=allowed and not conflict,
           position_pad_m=pad,yaw_pad_deg=angular)
        return r
