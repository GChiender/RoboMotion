"""Offline wheel/plane contact ablation for P30W. The existing floor is horizontal."""
import math
import mujoco as mj

def step(m,d,lookup,pair):
    # mj_step1 establishes the current world-frame joint axes and contact normals.
    mj.mj_step1(m,d)
    count=0
    if pair is not None:
        roll,side=pair
        if not (0<roll<=1 and 0<side<=1):
            raise ValueError('traction coefficient outside experiment')
        for c in d.contact:
            a,b=c.geom
            if a!=0 or b not in lookup:
                continue
            f=c.frame
            if c.dim!=3 or f[0]!=0 or f[1]!=0 or f[2]!=1:
                raise ValueError('expected horizontal floor and 3D elliptic cone')
            x,y,_=d.xaxis[lookup[b]]
            norm=math.hypot(x,y)
            if not norm>1e-6:
                raise ValueError('undefined rolling direction')
            rx,ry=y/norm,-x/norm
            f[3:]=(rx,ry,0.,-ry,rx,0.)
            c.friction[:2]=(roll,side)
            count+=1
        if count:
            # Rebuild all frame-dependent intermediates before solving this same step.
            mj.mj_makeConstraint(m,d)
            mj.mj_island(m,d)
            mj.mj_projectConstraint(m,d)
            mj.mj_referenceConstraint(m,d)
    mj.mj_step2(m,d)
    return count
