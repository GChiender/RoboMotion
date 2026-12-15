"""C-only choice of a shared resampling offset, not a modification of the dynamics."""
import numpy as np

DEV = ('CL2', 'CL3', 'CR1', 'CR2')
D = ('D1L', 'D1R', 'D2L', 'D2R')
FREQUENCY = 2.1
THRESHOLD = .35
# From, to, sensor column, maximal absolute lag, taper at the transition.
RULES = {'small': (-300, 0, 0, 4, False),
         'shift': (-300, 0, 0, 240, False),
         'anchor': (-300, 0, 0, 240, True),
         'early': (-1500, -300, 0, 240, False),
         'gyro': (-300, 400, 5, 240, False),
         'stress': (-300, 0, 0, 480, False)}
WINDOWS = ((-1500,-300), (-300,-100), (-100,0), (-300,0), (0,100), (100,400), (0,400), (-300,400))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def shift(t, lag, taper):
    if not np.isfinite(lag) or abs(lag) > (240 if taper else 480) or np.any(np.diff(t) <= 0):
        raise ValueError('unsupported lag or ordering')
    factor = np.clip(-t / 300., 0., 1.) if taper else 1.
    return t + lag * factor


def sample(t, y, target):
    if (np.any(np.diff(t) <= 0) or np.any(np.diff(target) <= 0) or len(t) != len(y)
            or not len(target) or not np.isfinite(target).all() or not np.isfinite(t).all()
            or target[0] < t[0] or target[-1] > t[-1]):
        raise ValueError('incomplete timing')
    # Handle vector-valued signals at one common instant, preserving an exact
    # identity when a target lies on the original sample grid.
    i = np.minimum(t.searchsorted(target, side='right') - 1, len(t)-2)
    f = (target - t[i]) / (t[i+1] - t[i])
    if y.ndim == 2:
        f = f[:, None]
    return y[i] * (1-f) + y[i+1] * f


def mask(e, a, b):
    take = (e['t'] >= a) & (e['t'] < b)
    if not take.any():
        raise ValueError('no support')
    return take


def query(e, take, lag, taper):
    times = e['sim_t'][take]
    adjusted = shift(times, lag, taper)
    if taper:
        adjusted[e['t'][take] >= 0] = times[e['t'][take] >= 0]
    return adjusted


def select(events):
    if len(events) != 4 or {e['event'] for e in events} != set(DEV):
        raise ValueError('C only, exactly four distinct stops')
    lookup = {e['event']:e for e in events}
    table, choices, folds = [], {'raw':0}, {}
    for method, (a, b, column, radius, taper) in RULES.items():
        losses = []
        for lag in range(-radius, radius+1, 2):
            scores = {}
            for name in DEV:
                e = lookup[name]
                take = mask(e, a, b)
                x = sample(e['sim_t'], e['sim'][:, column], query(e, take, lag, taper))
                scores[name] = rms(x - e['real'][take, column])
            loss = rms(list(scores.values()))
            if not np.isfinite(loss):
                raise ValueError('invalid score')
            losses.append(dict(method=method, lag_ms=lag, **scores, loss=loss))

        def best(removed=None):
            def key(row):
                value = rms([row[name] for name in DEV if name != removed])
                return value, abs(row['lag_ms']), row['lag_ms']
            return min(losses, key=key)['lag_ms']

        choices[method] = best()
        folds[method] = {name:best(name) for name in DEV}
        for row in losses:
            row['selected'] = int(choices[method] == row['lag_ms'])
        table.extend(losses)
    return choices, folds, table


def harmonic(t, y):
    if len(t) < 8 or not np.isfinite(y).all() or np.any(np.diff(t) <= 0):
        raise ValueError('invalid harmonic data')
    phase = (t - t[0]) * (2 * np.pi * FREQUENCY / 1000)
    basis = np.column_stack([np.ones(len(t)), np.cos(phase), np.sin(phase)])
    beta, _, rank, _ = np.linalg.lstsq(basis, y, rcond=None)
    energy = np.var(y)
    if rank < 3 or energy < 1e-14:
        return 0., 0., None
    score = 1 - np.mean((y - basis @ beta)**2) / energy
    return float(max(score, 0)), float(np.hypot(*beta[1:])), float(np.arctan2(-beta[2],beta[1]))


def phase(t, y, x):
    r, a, p = harmonic(t, y)
    s, b, q = harmonic(t, x)
    reliable = min(r, s) >= THRESHOLD
    # Positive phase means the simulation leads. The corresponding shift to
    # align the observation has the opposite sign.
    cycles = ((q-p)/(2*np.pi) + .5) % 1 - .5 if reliable else None
    return dict(real_r2=r, sim_r2=s, real_amplitude=a, sim_amplitude=b,
                reliable=int(reliable), phase_cycles=cycles,
                lag_ms=-1000*cycles/FREQUENCY if reliable else None)


def projected_energy(t, err):
    """Orthogonal projection on demeaned 2.1 Hz sine and cosine. No constant term."""
    x = (t - t[0]) * (2 * np.pi * FREQUENCY / 1000.)
    h = np.column_stack((np.cos(x), np.sin(x)))
    h -= h.mean(axis=0)
    coef, _, rank, _ = np.linalg.lstsq(h, err, rcond=None)
    if rank != 2 or not np.isfinite(coef).all():
        raise ValueError('harmonic projection')
    return np.square(h @ coef).sum(axis=0), np.square(err).sum(axis=0)
