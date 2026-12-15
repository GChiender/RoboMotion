"""Pure paired measurements. No missing station is treated as zero error."""
import numpy as np


def delta(before,after):
    return None if before is None or after is None else after-before


def window(values):
    # Row 0 is the endpoint before the first observed command.
    # Remaining rows contain each 20 ms endpoint and maxima over its 40 substeps.
    a=np.asarray(values)
    if (a.shape!=(71,9) or not np.isfinite(a).all() or not np.all(np.diff(a[:,0])==20)
            or np.any(a[:,8]) or np.any(a[:,6:8]<0)):
        raise ValueError('incomplete stop window')
    speed=np.hypot(a[:,3],a[:,4])
    if np.any(speed[1:]>a[1:,6]+1e-12) or np.any(abs(a[1:,5])>a[1:,7]+1e-12):
        raise ValueError('missed endpoint')
    return dict(drift_mm=float(1000*np.linalg.norm(a[:,1:3]-a[0,1:3],axis=1).max()),
                peak_sample_mps=float(speed.max()),peak_yaw_rad_s=float(abs(a[:,5]).max()),
                peak_physics_mps=float(max(speed[0],a[1:,6].max())),
                peak_omega_rad_s=float(a[1:,7].max()))


def divergence(a,b):
    """First exact disagreement on common samples, not a response threshold."""
    if (a.ndim<2 or a.shape[1:]!=b.shape[1:] or
        not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('incompatible samples')
    n=min(len(a),len(b))
    rows=np.flatnonzero(np.any(a[:n]!=b[:n],axis=tuple(range(1,a.ndim))))
    return int(rows[0]) if len(rows) else None
