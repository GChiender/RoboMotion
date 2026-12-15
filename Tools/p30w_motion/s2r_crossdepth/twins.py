"""Common-epoch interval arithmetic, with no image or hardware dependencies."""
import numpy as np

MS = 1_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def event(t, turns):
    return next((name for name, a, b in turns if a <= t < b), 'outside')


def intersect(a, b):
    for intervals in (a, b):
        require(all(lo < hi for lo, hi in intervals)
                and all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])), 'invalid support')
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            result.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def runs(clock, flags, limit):
    """Intervals where the latest observation is true, capped, with an unknown right tail."""
    require(len(flags) == len(clock) and limit > 0, 'bad limits')
    result = []
    for x, y, flag in zip(clock[:-1], clock[1:], flags[:-1], strict=True):
        require(x < y, 'clock')
        if flag:
            onset = result.pop()[0] if result and result[-1][1] == x else x
            result.append((onset, min(y, x+limit)))
    return result


def delayed(clock, limit):
    require(limit > 0 and all(x < y for x, y in zip(clock, clock[1:])), 'clock')
    return [(x+limit, y) for x, y in zip(clock, clock[1:]) if y-x > limit]


def persistent(seq, ns, same):
    """Two repeated transitions, provided that both are continuous."""
    require(len(seq) == len(ns) == len(same)+1, 'length')
    continuous = [bool(same[i]) and seq[i+1] == seq[i]+1 and 0 < ns[i+1]-ns[i] <= 150*MS
                  for i in range(len(same))]
    return [False] + [i > 0 and continuous[i-1] and v for i,v in enumerate(continuous)]


def gyro(t, y, a, b):
    """Linear interpolation of body rates. Return mean wz and exact rms of 3D norm."""
    require(a < b and y.shape == (len(t), 3), 'integration interval')
    i = int(np.searchsorted(t, a, side='right'))-1
    j = int(np.searchsorted(t, b))
    if i < 0 or j >= len(t):
        return None
    part = t[i:j+1]-a
    data = y[i:j+1]
    widths = np.diff(part)
    require(len(widths) and np.isfinite(data).all() and widths.min() > 0, 'IMU')
    if widths.max() > 6*MS:
        return None
    z = data.copy()
    z[0] = data[0] + (data[1]-data[0])*(-part[0]/widths[0])
    z[-1] = data[-1] + (data[-1]-data[-2])*((b-a-part[-1])/widths[-1])
    part[0], part[-1] = 0, b-a
    weights = np.diff(part)/(b-a)
    square = (z[1:]**2 + z[1:]*z[:-1] + z[:-1]**2).sum(axis=1)/3
    return (float(weights@((z[1:,2]+z[:-1,2])/2)), float(np.sqrt(weights@square)))


def nearest(a, b):
    """Indices on a second monotone clock, preferring the earlier sample on ties."""
    for v in (a,b):
        require(len(v) > 0 and all(x < y for x, y in zip(v,v[1:])), 'clock')
    j=0
    result=[]
    for t in a:
        while j+1 < len(b) and abs(b[j+1]-t) < abs(b[j]-t):
            j+=1
        result.append(j)
    return result
