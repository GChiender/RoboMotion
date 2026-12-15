"""Offline planar body audit, independent of the planner and controller.

Use the 0.994 × 0.616 m centred rectangle of s2r_endtour.atlas. All
positive-height obstacles count as solid. Signed distances are in metres.
"""
from math import hypot
import numpy as np

HALF_LENGTH, HALF_WIDTH = .497, .308
RADIUS = hypot(HALF_LENGTH, HALF_WIDTH)
GUARD = 1e-10


def _distance(dx, dy, hx, hy, c, s, world_gap):
    """Exact rectangle gap. Negative values are minimum translation depths."""
    a, b = HALF_LENGTH, HALF_WIDTH
    fx = c*dx + s*dy
    fy = c*dy - s*dx
    # Facets of the Minkowski sum have the two normals of each rectangle.
    axis = np.maximum.reduce([world_gap, np.abs(fx)-a-hx*np.abs(c)-hy*np.abs(s),
                              np.abs(fy)-b-hx*np.abs(s)-hy*np.abs(c)])
    # Separated convex polygons attain their minimum at a vertex/edge pair.
    # Check both directions, including the possibility of a nearest vertex.
    corner2 = np.full_like(axis, np.inf)
    for i in (-1, 1):
        for j in (-1, 1):
            gx = np.maximum(0., np.abs(dx+i*a*c-j*b*s)-hx)
            gy = np.maximum(0., np.abs(dy+i*a*s+j*b*c)-hy)
            np.minimum(corner2, gx*gx+gy*gy, out=corner2)
            gx = np.maximum(0., np.abs(fx+i*hx*c+j*hy*s)-a)
            gy = np.maximum(0., np.abs(fy-i*hx*s+j*hy*c)-b)
            np.minimum(corner2, gx*gx+gy*gy, out=corner2)
    return np.where(axis <= 0, axis, np.sqrt(corner2))


def _minimum(size, boxes, poses):
    w, h = size
    x, y, yaw = poses.T
    c, s = np.cos(yaw), np.sin(yaw)
    rx = HALF_LENGTH*np.abs(c) + HALF_WIDTH*np.abs(s)
    ry = HALF_LENGTH*np.abs(s) + HALF_WIDTH*np.abs(c)
    walls = np.array([x-rx, w-x-rx, y-ry, h-y-ry])
    wall, row = np.unravel_index(walls.argmin(), walls.shape)
    best = walls[wall, row]
    obstacle = ('wall:left','wall:right','wall:bottom','wall:top')[wall]
    for name, (l, b, r, t, _) in boxes:
        dx, dy = x-(l+r)/2, y-(b+t)/2
        hx, hy = (r-l)/2, (t-b)/2
        world_gap = np.maximum(np.abs(dx)-hx-rx, np.abs(dy)-hy-ry)
        candidates = np.flatnonzero(world_gap <= best + GUARD)
        if len(candidates):
            k = candidates
            d = _distance(dx[k], dy[k], hx, hy, c[k], s[k], world_gap[k])
            i = d.argmin()
            if d[i] < best:
                best, row, obstacle = d[i], k[i], name
    return float(best), int(row), obstacle


SWEEP_M = .004


def _phase(size, boxes, path, offset):
    """Bound minimum clearance on a time interval with fixed geometry."""
    if len(path) == 1:
        best, _, name = _minimum(size, boxes, path)
        return best-GUARD, best, name, offset, 1
    delta = np.diff(path, axis=0)
    # Shortest angle, including wrapped headings. Preserve sign on an exact pi tie.
    delta[:,2] = np.arctan2(np.sin(delta[:,2]), np.cos(delta[:,2]))
    length = np.hypot(*delta[:,:2].T) + RADIUS*np.abs(delta[:,2])
    parts = np.maximum(1, np.ceil(length/SWEEP_M).astype(np.int64))
    # Any pose in the interval is within this displacement of a sampled endpoint.
    # Support functions in any unit direction differ by at most this amount,
    # so the same bound holds for signed distance, even during overlap.
    uncertainty = float((length/parts).max()*.5)
    edge = np.r_[0, np.cumsum(parts)]
    count = int(edge[-1])+1
    best = float('inf')
    for begin in range(0, count, 32768):
        k = np.arange(begin, min(begin+32768, count))
        at = np.searchsorted(edge, k, side='right')-1
        i = np.minimum(at, len(parts)-1)
        u = (k-edge[i])/parts[i]
        sample = path[i] + delta[i]*u[:,None]
        if int(k[-1]) == count-1:
            sample[-1] = path[-1]
        d, row, name = _minimum(size, boxes, sample)
        if d < best:
            best, source_row, obstacle = d, int(at[row])+offset, name
    return best-uncertainty-GUARD, best, obstacle, source_row, count


def _boxes(size, boxes, label):
    w,h = size
    result = []
    for j,box in enumerate(boxes):
        value = np.asarray(box, float)
        if value.shape != (5,) or not np.isfinite(value).all():
            raise ValueError(f'{label}:{j} must contain five finite coordinates')
        l,b,r,t,z = value
        if not (0 <= l < r <= w and 0 <= b < t <= h and z > 0):
            raise ValueError(f'{label}:{j} invalid volume')
        result.append((f'{label}:{j}', value))
    return result


def audit(geometry, extra, xyyaw, extra_start):
    """Return a conservative bracket for the closest footprint approach.

    xyyaw is a nonempty (n,3) array at the body centre, metres and radians.
    Interpolate linearly in xy and by shortest yaw. extra_start is the first
    row with the new boxes in effect, zero-based, None or n for never.
    row indexes the sample witnessing sampled_m, using the left row for an
    interior interpolant. Only safe=True certifies positive model clearance.
    contact=True means a sampled gap of at most GUARD. Both false means
    unresolved between samples. No physical forces, timing or tracking model.
    """
    size = np.asarray(geometry['size'], float)
    if size.shape != (2,) or not np.isfinite(size).all() or size.min() <= 0:
        raise ValueError('invalid map size')
    fixed = _boxes(size, geometry['boxes'], 'fixed')
    added = _boxes(size, extra, 'extra')
    path = np.asarray(xyyaw, float)
    if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
        raise ValueError('expected finite nonempty (n,3) path')
    n = len(path)
    start = n if extra_start is None else extra_start
    if isinstance(start, bool) or not isinstance(start, (int,np.integer)) or not 0 <= start <= n:
        raise ValueError('extra_start outside [0,n]')
    start = int(start)
    if start == n or not added:
        phases = [_phase(size, fixed, path, 0)]
    else:
        phases = [_phase(size, fixed+added, path[start:], start)]
        if start:
            # Include the old left-limit pose. Its uncertainty must not be
            # charged to an object which appears only at the next instant.
            phases.append(_phase(size, fixed, path[:start+1], 0))
    lower = min(p[0] for p in phases)
    _, sample, name, row, _ = min(phases, key=lambda p:(p[1], p[3]))
    return dict(lower_m=lower, sampled_m=sample, safe=lower>0, contact=sample<=GUARD,
                obstacle=name, row=row, substeps=sum(p[4] for p in phases))
