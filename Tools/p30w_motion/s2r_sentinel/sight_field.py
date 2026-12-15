"""Planar line-of-sight diagnostic only. No control interface or trajectory replay."""
from math import cos, sin, hypot, dist
import numpy as np
from patrol30 import route
from s2r_jointloop import sight
from s2r_vantage.field import flank


def visible(scene, x, y, a, b):
    """Closed slab intersection. Tangency blocks the centre ray."""
    x, y, a, b = np.broadcast_arrays(x, y, a, b)
    mask = np.ones(a.shape, dtype=bool)
    for left, bottom, right, top, _ in scene['boxes']:
        low = np.zeros(a.shape)
        high = np.ones(a.shape)
        for origin, d, lo, hi in ((x, a-x, left, right), (y, b-y, bottom, top)):
            parallel = abs(d) < 1e-12
            d = np.where(parallel, 1., d)
            p, q = (lo-origin)/d, (hi-origin)/d
            low = np.where(parallel, np.where((lo <= origin) & (origin <= hi), low, 2.),
                           np.maximum(low, np.minimum(p, q)))
            high = np.where(parallel, high, np.minimum(high, np.maximum(p, q)))
        mask &= low > high + 1e-12
    return mask


def first(scene, legs):
    """First valid straight interval in the actual waypoint order."""
    p = scene['start']
    for index, q in enumerate((point for leg in legs for point in leg), 1):
        if dist(p, q) >= 1.4 - 1e-9:
            try:
                flank(dict(scene, start=p), [q], {}, 1)
            except ValueError as exc:
                if str(exc) != 'insufficient crossing space':
                    raise
            else:
                return index, p, q
        p = q
    return None


def time_windows(samples):
    """Milliseconds to first possible glimpse and unbroken interval adjacent to entry."""
    hits = np.flatnonzero(samples)
    gaps = np.flatnonzero(~samples)
    return (int(hits[-1]+1) if hits.size else 0, int(gaps[0]) if gaps.size else len(samples))


EDGE = .845  # Continuous limit of a coordinate rounded to nearest cm, threshold .84.


def profile(scene, c):
    """A disc moving in a straight line, observer kept parallel to the route."""
    x, y = scene['start']
    h = c['anchor'][2]
    dx, dy = cos(h), sin(h)
    sign = -c['side']
    offset = c['line_offset']
    cx, cy = x+1.4*dx, y+1.4*dy

    def point(d):
        return cx-sign*d*dy, cy+sign*d*dx

    def fits(d):
        return route.clear(scene, (cx,cy), point(d), .14)

    # Reachability includes the whole segment. An isolated free point past a wall is invalid.
    lo, hi = 0., hypot(*scene['size'])
    for _ in range(35):
        mid = (lo+hi)/2
        if fits(mid):
            lo = mid
        else:
            hi = mid
    space = max(0, int((lo-EDGE)*1000 + 1e-6))
    # Midpoints in 1 ms bins (1 mm). Bins straddling the physical boundary excluded.
    lead = (np.arange(space)+.5)/1000
    lateral = EDGE+lead
    a, b = point(lateral)

    def ray(station):
        return visible(scene, x+station*dx, y+station*dy, a, b)

    def optical(station):
        along = 1.4-station
        cone = (along-.30 > .10) & (lateral*sight.F <= sight.W/2*(along-.30))
        return cone, cone & ray(station+.30)

    cone, front = optical(0.)
    # Rear camera looks in the opposite direction. All test points here are forward.
    rear = (-1.4-.30 > .10) & (lateral*sight.F <= sight.W/2*(-1.4-.30))
    los = ray(0.)
    # All stations keep the crossing inside the longitudinal expanded sector.
    ranging = (np.round(lateral, 2) <= 1.10) & los
    f_first, f_ms = time_windows(front)
    r_first, r_ms = time_windows(ranging)
    ext = sign*offset+1.62
    base = sign*offset+.72
    ok = fits(ext)
    return dict(
        entry_x=point(EDGE)[0],entry_y=point(EDGE)[1],spawn_y_local=sign*base,
        wall_limit_m=round(lo,6), space_ms=space, sudden_ms=max(0,round((base-EDGE)*1000)),
        extension900=int(ok),extension900_lead_ms=round((ext-EDGE)*1000) if ok else None,
        extension900_front_ms=min(f_ms,round((ext-EDGE)*1000)) if ok else None,
        los_ms=time_windows(los)[1], cone_ms=time_windows(cone)[1],
        front_blocked_ms=int(np.count_nonzero(cone & ~front)),
        front_first_ms=f_first,front_ms=f_ms,rear_ms=time_windows(rear)[1],
        range_first_ms=r_first,range_ms=r_ms,range_margin_ms=max(0,r_ms-100),
        front_margin_ms=max(0,f_ms-180),fused_ms=time_windows(front | ranging)[1],
        wait25_ms=time_windows(optical(.25)[1])[1],wait50_ms=time_windows(optical(.50)[1])[1],
        v10_ms=time_windows(optical(np.maximum(0.,.25-.10*lead))[1])[1],
        v15_ms=time_windows(optical(np.maximum(0.,.25-.15*lead))[1])[1])
