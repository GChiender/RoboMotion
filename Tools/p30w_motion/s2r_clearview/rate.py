"""Sensitivity to wheel drive power limits, in N m, rad/s and W."""
import numpy as np

TORQUE = 60.
SPEED = 15.
POWER = TORQUE * SPEED / 4
GRID = [('SR9', None), ('envelope', None)]
GRID += [('wheel', POWER / n) for n in (2,4,8,16,32)]
GRID += [('bank', 4*POWER / n) for n in (4,8,16,32,64)]


def limit(tau, omega, trial):
    """Limit positive work only. Leave braking and the standstill torque alone."""
    if (not 0 <= trial < len(GRID) or tau.shape != (4,) or omega.shape != (4,)
            or not np.isfinite(tau).all() or not np.isfinite(omega).all()):
        raise ValueError('wheel drive inputs')
    if trial == 0:
        return tau.copy()
    mode, cap = GRID[trial]
    u = tau.astype(float)
    power = 0.
    for j in range(4):
        v = omega[j]
        if tau[j]*v <= 0:
            continue
        bound = TORQUE * max(0., 1. - abs(v)/SPEED)
        if mode == 'wheel':
            bound = min(bound, cap/abs(v))
        if abs(u[j]) > bound:
            u[j] = np.copysign(bound, v)
        power += u[j]*v
    if mode == 'bank' and power > cap:
        u[u*omega > 0] *= cap/power
    return u


def stats(omega, demand, delivered, dt):
    """Count interventions separately from how often nominal drive limits bind."""
    drive = np.maximum(omega*demand, 0)
    work = np.maximum(omega*delivered, 0)
    boundary = TORQUE * np.maximum(0., 1.-abs(omega)/SPEED)
    over = ((drive>0) & (abs(demand)>boundary))
    changes = demand!=delivered
    ix = np.flatnonzero(changes.any(axis=1))
    return dict(steps=len(drive), edits=len(ix), axis_edits=int(changes.sum()),
                affected=int(changes.any(axis=0).sum()), first_ms=float(ix[0]*dt*1000) if len(ix) else None,
                envelope_steps=int(over.any(axis=1).sum()), speed_max=float(abs(omega).max()),
                overspeed_steps=int((abs(omega)>SPEED).any(axis=1).sum()),
                request_peak_Nm=float(abs(demand).max()), delivered_peak_Nm=float(abs(delivered).max()),
                wheel_demand_W=float(drive.max()), bank_demand_W=float(drive.sum(axis=1).max()),
                wheel_W=float(work.max()), bank_W=float(work.sum(axis=1).max()),
                positive_J=float(work.sum()*dt), cut_J=float((drive-work).sum()*dt))
