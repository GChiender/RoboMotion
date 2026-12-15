"""Sign, support, and model selection of a load-dependent rolling moment."""
import numpy as np

GRID=(0.,.5,1.,2.,4.)
SCORE=('leg_rmse','wheel_rmse','rr_rmse','gyro_rmse','tilt_deg','yaw_rmse_deg')


def torque(omega,load,mm):
    if mm not in GRID or omega.shape!=load.shape:
        raise ValueError('unknown rolling arm')
    return -mm*.001*load*omega/np.sqrt(omega**2+.15**2)


def allocate(n,gap,arm):
    if n.shape!=(4,) or n.shape!=gap.shape or n.min()<0 or not np.isfinite([n,gap]).all():
        raise ValueError('bad normal or geometry')
    x=np.where(gap<=0.,n,0.)
    if arm in ('local','base'):
        return x
    if arm=='mirror':
        return x[[1,0,3,2]]
    if arm=='equal':
        return np.full(4,x.mean())
    raise ValueError('load assignment')


def select(rows):
    if (len(rows)!=len(GRID) or {r['mm'] for r in rows}!=set(GRID)
            or any(r['sequence']!='D1' for r in rows)):
        raise ValueError('complete D1 rows only')
    values={r['mm']:np.array([r[k] for k in SCORE]) for r in rows}
    if np.min(values[0.])<=0 or not all(np.all(np.isfinite(v)&(v>=0)) for v in values.values()):
        raise ValueError('invalid scores')
    ratios={k:float(np.mean(v/values[0.])) for k,v in values.items()}
    eligible=[r['mm'] for r in rows if r['mm']>0 and r['first30_ms'] is None]
    if not eligible:
        raise ValueError('all trials tilted')
    return min(eligible,key=lambda k:(ratios[k],k)),ratios
