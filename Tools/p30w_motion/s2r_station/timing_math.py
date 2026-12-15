"""Intervals of observed threshold crossings. Times are integer board nanoseconds."""
import numpy as np

MS = 1_000_000


def pulses(u):
    """Half-open runs, including those censored by recording boundaries."""
    active = np.any(u != 0, axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(i), int(j)) for i, j in edges.reshape(-1, 2)]


def mix(u):
    return int(np.count_nonzero((u[:, 0] != 0) & (u[:, 1] != 0)))


def bounds(a, b, c, d):
    """Conservative difference of two crossing brackets [a,b] and [c,d]."""
    if not a < b or not c < d:
        raise ValueError('clock')
    return (int(c)-int(b))/MS, (int(d)-int(a))/MS


def response(t, y, start, end, limit, settle=False):
    """Absolute velocity threshold, retaining censoring and raw bracket endpoints."""
    i, j = t.searchsorted([start, end])
    a = max(0, t.searchsorted(start - 30*MS, side='right') - 1) if not settle else i-1
    if not i or i >= j or (not settle and t[a] > start - 30*MS):
        return dict(status='short')
    if np.any(np.diff(t[a:i+1]) > limit):
        return dict(status='board_gap')
    if not settle and np.max(y[a:i]) > .05:
        return dict(status='active_baseline')
    begin = None
    for k in range(i, j):
        if t[k] - t[k-1] > limit:
            return dict(status='board_gap')
        hit = y[k] <= .05 if settle else y[k] > .05
        if not hit:
            begin = None
            continue
        if begin is None:
            begin = k
        if (t[k]-t[begin] >= 500*MS if settle else k-begin >= 2):
            if settle and begin == i and y[i-1] <= .05:
                return dict(status='already_quiet', confirm_ms=(t[k]-start)/MS)
            return dict(status='observed', lo_ms=(t[begin-1]-start)/MS,
                        hi_ms=(t[begin]-start)/MS, confirm_ms=(t[k]-start)/MS,
                        previous_ns=int(t[begin-1]), first_ns=int(t[begin]), confirm_ns=int(t[k]))
    return dict(status='unconfirmed' if begin is not None else 'no_crossing')


def transition(t, i, j, next_start, tm, kd):
    """Pair an entire SE2 pulse with one mode cycle or give the censoring reason."""
    if i == 0 or j == len(t):
        return 'boundary', None, None
    edges = np.flatnonzero(np.diff(kd)) + 1
    enter = [k for k in edges if t[i] <= tm[k] < t[j]]
    leave = [k for k in edges if t[j] <= tm[k] < next_start and kd[k-1] == 3 and kd[k] == 5]
    if not enter:
        return 'no_entry', None, None
    if len(enter) != 1 or tuple(kd[enter[0]-1:enter[0]+1]) != (5, 3):
        return 'multiple_or_prior', None, None
    if len(leave) != 1 or tuple(kd[leave[0]-1:leave[0]+1]) != (3, 5):
        return 'exit_unresolved', None, None
    return 'paired', enter[0], leave[0]


def nearest_prior(t, source, limit):
    """Use only past data. Invalid rows have index -1."""
    z = source.searchsorted(t, side='right') - 1
    valid = z >= 0
    valid[valid] = (t[valid] - source[z[valid]]) <= limit
    return np.where(valid, z, -1)


def earlier_leg(t, target, start, enter):
    """Test if an MIT leg target already moved before wheel mode entry."""
    a = t.searchsorted(start-500*MS,side='right') - 1
    i,j = t.searchsorted([start,enter])
    if a < 0 or i >= j or j >= len(t):
        return dict(leg_status='short')
    if (np.diff(t[a:j+1]) > 4*MS).any():
        return dict(leg_status='board_gap')
    leg = target[a:j,np.arange(16)%4!=3,0]
    dev = abs(leg-leg[i-a-1]).max(1)
    idle, active = dev[:i-a], dev[i-a:]
    r = dict(leg_idle_peak_rad=float(idle.max()), leg_pre_peak_rad=float(active.max()),
             pre_wheel_target_peak=float(abs(target[i:j,3::4,1]).max()))
    if idle.max() > .02:
        return dict(r, leg_status='active_baseline')
    for k in range(len(active)-2):
        if np.all(active[k:k+3] > .02):
            return dict(r, leg_status='observed',leg_lo_ms=(t[i+k-1]-start)/MS,
                        leg_hi_ms=(t[i+k]-start)/MS, leg_confirm_ms=(t[i+k+2]-start)/MS)
    return dict(r, leg_status='no_crossing')
