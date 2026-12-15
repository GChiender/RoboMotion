"""Observation deadlines on the archived simulator's clock. Never used for control."""
from math import ceil, floor, isfinite

import numpy as np

TICK = 20
LEAD = 500


def budget(appearance, entry):
    """Ideal zero-latency discovery vs 500 ms of whole command intervals."""
    if not (isfinite(appearance) and isfinite(entry) and 0 <= appearance <= entry and entry >= LEAD):
        raise ValueError('invalid event time')
    due = floor(entry/TICK)*TICK - LEAD
    tick = ceil(appearance/TICK)*TICK
    return dict(appearance_ms=appearance, entry_ms=entry, ideal_lead_ms=entry-appearance,
                deadline_ms=due, instant_tick_ms=tick, missing_ms=max(0, tick-due),
                prior_notice_ms=max(0, appearance-due))


def latest_change(cmd, due):
    """Last tick to change a paired empty run for zero command at due, ignoring inertia."""
    cmd = np.asarray(cmd)
    if (due < 0 or due % TICK or cmd.ndim != 2 or cmd.shape[1] != 3 or
            len(cmd)*TICK <= due or not np.isfinite(cmd).all()):
        raise ValueError('invalid ramp record')
    delta = np.array([.02, .02, .04])
    i = due//TICK
    for j in range(i, 0, -1):
        # A change at j can use steps j through i, including both ends.
        if np.all(abs(cmd[j-1]) <= delta*(i-j+1) + 1e-12):
            return j*TICK
    return 0  # warm start has zero command


def occupied(active, start, end):
    """Measure exact 0.5 ms exposure to a held 20 ms state on [start, end)."""
    if not (0 <= start < end <= len(active)*TICK):
        raise ValueError('invalid interval')
    return sum(min((k+1)*TICK, end) - max(k*TICK, start)
               for k in range(floor(start/TICK), ceil(end/TICK)) if active[k])


def quiet_at(busy, stop):
    """Start of a quiet suffix before stop (an exclusive tick index)."""
    if not 0 < stop <= len(busy):
        raise ValueError('truncated interval')
    last = np.flatnonzero(busy[:stop])
    return (int(last[-1])+1)*TICK if last.size else 0
