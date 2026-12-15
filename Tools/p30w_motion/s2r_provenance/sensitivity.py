"""A fixed-clock shadow of the stereo residual test. Never calls the physics engine."""
import numpy as np


def metric(x):
    """Pairwise norm and norm of the 25-pair vector mean."""
    err = np.hypot(x[:,0], x[:,1])
    avg = np.full(len(x), -1.)
    if len(x) >= 25:
        blocks = np.lib.stride_tricks.sliding_window_view(x, 25, axis=0)
        means = blocks.mean(axis=-1)
        avg[24:] = np.hypot(means[:,0], means[:,1])
    return err, avg


def first(ok, err, avg, threshold):
    indices = np.flatnonzero(~ok | (err > .020) | (avg > threshold))
    if not len(indices):
        return None, None
    i = int(indices[0])
    return i, ('stereo_invalid' if not ok[i] else 'mismatch' if err[i] > .020 else 'offset')


def classify(t, onset, earliest, resume):
    if t is None:
        return 'miss'
    if t < onset:
        return 'early'
    if t < earliest:
        return 'blind'
    return 'caught' if t < resume else 'late'


def local(q, digits, frozen):
    """Preserve both roundings in mission.packet and fixture.Capture, including ties."""
    xy = np.fromiter((round(round(float(v), 6), digits) for v in q[:,:2].flat),
                     dtype=np.float64, count=len(q)*2).reshape(-1,2)
    if frozen is not None:
        xy[frozen:] = xy[frozen]
    return xy
