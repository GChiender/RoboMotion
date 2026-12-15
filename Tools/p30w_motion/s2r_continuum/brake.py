"""Centroidal balance diagnostics restricted to stored simulation and telemetry."""
import numpy as np


def require(ok,label):
    if not ok:
        raise ValueError(label)


def quadrature(t):
    require(t.ndim==1 and t.dtype==np.int64 and len(t)>=2 and (np.diff(t)>0).all(),'time')
    d=np.diff(t)*.5e-9
    return np.r_[d,0.]+np.r_[0.,d]


def rates(rows):
    """Columns Izz, total Lz, roll/pitch residual, legs and wheel motion."""
    return (rows[:,1]-rows[:,2:].sum(axis=1))/rows[:,0]


def budget(t,real,sim):
    """Decompose trapezoidal integrated heading error without losing the inertia cross term."""
    w=np.degrees(quadrature(t))
    for x in (real,sim):
        require(x.shape==(len(t),5) and np.isfinite(x).all() and (x[:,0]>0).all(),'balance')
    delta=sim-real
    dH=delta[:,1]
    k=.5*(1/sim[:,0]+1/real[:,0])
    mean=.5*(sim+real)
    inertia=(mean[:,1]-mean[:,2:].sum(axis=1))*(1/sim[:,0]-1/real[:,0])
    out=dict(entry=(w@k)*dH[0],net=(w*k)@(dH-dH[0]),
             lean=-(w*k)@delta[:,2],leg=-(w*k)@delta[:,3],wheel=-(w*k)@delta[:,4],inertia=w@inertia)
    total=w@(rates(sim)-rates(real))
    require(abs(sum(out.values())-total)<1.e-8,'closure')
    return dict(**out,total=total)


def kick(vertical,angular,jac,impulse):
    """Rotate the whole system around a world-vertical line through its COM."""
    require(vertical.shape==(3,) and angular.ndim==1 and len(angular)>=6 and
            jac.shape==(3,len(angular)) and np.isfinite(impulse) and
            all(np.isfinite(y).all() for y in (vertical,angular,jac)),'inputs')
    require(abs(vertical@vertical-1.)<1.e-9 and np.abs(angular[:3]).max()<1.e-9 and
            np.abs(jac[:,:3]-np.eye(3)).max()<1.e-9,'coordinates')
    inertia=angular[3:6]@vertical
    require(inertia>1.e-8,'yaw inertia')
    out=np.zeros(len(angular))
    out[3:6]=vertical*(impulse/inertia)
    out[:3]=-jac[:,3:6]@out[3:6]
    require(abs(angular@out-impulse)<1.e-8 and np.abs(jac@out).max()<1.e-9,'kick')
    return out


def before(grid,imu,joint,cut):
    require(all(t.ndim==1 and t.dtype==np.int64 and len(t)>=2 and np.min(np.diff(t))>0
                for t in (grid,imu,joint)) and isinstance(cut,(int,np.integer)),'observation clocks')
    n=grid.searchsorted(cut)-1
    require(n>=0 and cut-grid[n]<=500000,'grid')
    i=imu.searchsorted(grid[n],'right')-1
    require(i>=0 and grid[n]-imu[i]<=10000000,'IMU gap')
    j=joint.searchsorted(imu[i],'right')-1
    require(j>=0 and imu[i]-joint[j]<=4000000,'joint gap')
    return int(n),int(i),int(j)
