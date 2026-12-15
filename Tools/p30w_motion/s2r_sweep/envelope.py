"""Offline SE(2) audit of a stationary vertical corridor against a moving warning box.

No robot or simulator dependencies. Units are metres, milliseconds and radians.
"""
import numpy as np

# Outward rounding of s2r_blind.audit.geometry, inclusive even at 0.5 cm ties.
_C, _A, _B = .75, 1.155, .845
_R = float(np.hypot(_C + _A, _B))
_EPS = 1.e-10  # guard for floating point in local map coordinates


def _pose(pose):
    p = np.asarray(pose, dtype=float)
    if p.ndim != 2 or not len(p) or p.shape[1] < 7 or not np.isfinite(p[:, :7]).all():
        raise ValueError("expected finite nonempty [x,y,z,qw,qx,qy,qz,...]")
    q = p[:, 3:7]
    n = np.linalg.norm(q, axis=1)
    if np.any(n < 1.e-12) or not np.isfinite(n).all():
        raise ValueError("invalid quaternion")
    w, i, j, k = (q / n[:, None]).T
    a, b = 1.-2*(j*j+k*k), 2*(w*k+i*j)
    if np.any(np.hypot(a, b) < 1.e-8):
        raise ValueError("horizontal heading undefined")
    return p[:, 0], p[:, 1], np.arctan2(b, a)


def _witness(dx, py, c, s, low, high):
    """Clip in world y, then check the actual rounded predicate at a point."""
    lo, hi = low - py, high - py
    for base, slope, l, h in ((dx*c, s, -.405, 1.905), (-dx*s, c, -.845, .845)):
        if abs(slope) < 1.e-15:
            continue
        v, u = (l-base)/slope, (h-base)/slope
        lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
    if lo <= hi:
        y = float(np.clip(py + .5*(lo+hi), low, high))
        fw, lat = dx*c+(y-py)*s, -dx*s+(y-py)*c
        if -.40 <= np.round(fw, 2) <= 1.90 and abs(np.round(lat, 2)) <= .84:
            return y


def sweep(pose, x=2.6, low=2., high=6., dt_ms=20., segment_ms=1.):
    """Test a fixed vertical line segment vs the rounded warning box for the full run.

    Linear position and shortest yaw interpolation. clear is true ONLY on certified
    separation. windows_ms bounds all possible contact intervals, including unresolved
    tangencies. A positive margin_m lower-bounds separation; negative values are
    conservative signed SAT bounds, not penetration. witness_ms/y is a checked point.
    """
    if (not np.isfinite([x,low,high,dt_ms,segment_ms]).all() or high < low or
            min(dt_ms,segment_ms) <= 0 or dt_ms/segment_ms > 65536):
        raise ValueError("invalid corridor or sampling interval")
    px, py, yaw = _pose(pose)
    da = np.diff(yaw)
    da = np.arctan2(np.sin(da), np.cos(da))
    if np.any(np.pi-np.abs(da) < 1.e-10):
        raise ValueError("ambiguous 180 degree step")
    if len(px) == 1:
        px, py, yaw, da = np.repeat(px,2), np.repeat(py,2), np.repeat(yaw,2), np.zeros(1)
        dt_ms = 0.
    mid, h = .5*(low+high), .5*(high-low)
    ux, uy = np.diff(px), np.diff(py)
    index = np.arange(len(da))
    frac = np.full(len(da), .5)
    half = .5
    leaves = []
    lower = float("inf")
    while len(index):
        d = x - (px[index]+frac*ux[index])
        e = mid - (py[index]+frac*uy[index])
        angle = yaw[index]+frac*da[index]
        c, s = np.cos(angle), np.sin(angle)
        ac, ass = np.abs(c), np.abs(s)
        # Separating axes of both convex sets. The line is a degenerate AABB.
        gap = np.maximum.reduce((
            np.abs(d-_C*c)-_A*ac-_B*ass,
            np.abs(e-_C*s)-h-_A*ass-_B*ac,
            np.abs(d*c+e*s-_C)-_A-h*ass,
            np.abs(-d*s+e*c)-_B-h*ac))
        # World axes rotate box corners at radius <= R. Body axes rotate line
        # endpoints at radius <= |relative midpoint|+h. Both translate <= |dp|.
        err = (half*np.hypot(ux[index],uy[index]) +
               2*np.sin(half*np.abs(da[index])/2)*np.maximum(_R,np.hypot(d,e)+h)+_EPS)
        split = (np.abs(gap) <= err) & (2*half*dt_ms > segment_ms)
        if np.any(~split):
            lower = min(lower, float(np.min((gap-err)[~split])))
        hit = (~split) & (gap <= err)
        if np.any(hit):
            center = index[hit]+frac[hit]
            leaves.append(np.column_stack((center-half,center+half)))
        index, frac = index[split], frac[split]
        half /= 2
        index = np.tile(index,2)
        frac = np.concatenate((frac-half,frac+half))
    windows = []
    wt = wy = None
    if leaves:
        pairs = np.concatenate(leaves)
        left, right = pairs[np.argsort(pairs[:,0])].T
        breaks = np.flatnonzero(left[1:] > right[:-1])+1
        windows = (np.column_stack((left[np.r_[0, breaks]],right[np.r_[breaks-1,len(right)-1]]))*dt_ms).tolist()
        for t in np.column_stack((left,(left+right)*.5,right)).ravel():
            i = min(int(t),len(da)-1)
            u = t-i
            a = yaw[i]+u*da[i]
            wy = _witness(x-(px[i]+u*ux[i]), py[i]+u*uy[i], np.cos(a),np.sin(a),low,high)
            if wy is not None:
                wt = float(t*dt_ms)
                break
    return dict(clear=not windows, windows_ms=windows, first_ms=windows[0][0] if windows else None,
                last_ms=windows[-1][1] if windows else None, witness_ms=wt, witness_y=wy,
                margin_m=lower)


def _distance(x, y, box):
    """Exact 2D polyline to closed rectangular footprint (possibly degenerate)."""
    x0,y0,x1,y1 = box[:4]
    if not np.isfinite([x0,y0,x1,y1]).all() or x0>x1 or y0>y1:
        raise ValueError("invalid footprint")
    best = np.min(np.hypot(x-np.clip(x,x0,x1), y-np.clip(y,y0,y1)))
    if best == 0 or len(x)==1:
        return best
    vx,vy = np.diff(x),np.diff(y)
    px,py = x[:-1],y[:-1]
    rx,ry = (x1-x0)/2,(y1-y0)/2
    dx,dy = (x0+x1)/2-px,(y0+y1)/2-py
    if np.any((np.abs(dx-vx/2)<=rx+np.abs(vx)/2+_EPS) &
              (np.abs(dy-vy/2)<=ry+np.abs(vy)/2+_EPS) &
              (np.abs(dx*vy-dy*vx)<=rx*np.abs(vy)+ry*np.abs(vx)+_EPS)):
        return 0.
    den = vx*vx+vy*vy
    den[den==0] = 1.
    for cx in (x0,x1):
        for cy in (y0,y1):
            u = np.clip(((cx-px)*vx+(cy-py)*vy)/den,0.,1.)
            best = min(best,np.min(np.hypot(cx-px-u*vx,cy-py-u*vy)))
    return best


def static_clearance(pose, scene, radius=.8):
    """Separate swept-disc check vs fixed map boxes and map boundaries."""
    x,y,_ = _pose(pose)
    w,h = scene["size"][:2]
    if not np.isfinite([radius,w,h]).all() or radius < 0 or min(w,h)<=0:
        raise ValueError("invalid radius or map dimensions")
    edge = float(min(x.min(),w-x.max(),y.min(),h-y.max()))
    box = min((float(_distance(x,y,b)) for b in scene["boxes"]), default=None)
    nearest = min(edge,box) if box is not None else edge
    return dict(clear=bool(nearest>radius+_EPS), distance_m=nearest, edge_m=edge,
                box_m=box, margin_m=float(nearest-radius))
