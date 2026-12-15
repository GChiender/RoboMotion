"""Read-only wheel residual algebra. Each mode has +1 at the right rear."""
from collections import deque
import numpy as np

BASIS = np.array([[1,1,1,1], [-1,1,-1,1], [-1,-1,1,1], [1,-1,-1,1]]) / 4
MS = 1_000_000


def modes(x):
    if x.ndim != 2 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError('need finite FL FR RL RR')
    return x @ BASIS.T


def ratio(z, y):
    if z.ndim != 1 or y.shape != z.shape or not np.isfinite([z,y]).all() or not z@z:
        raise ValueError('unsupported fit')
    return float(z@y/(z@z))


def partition(error, gyro_error, k):
    common, side, rear, diagonal = modes(error).T
    rr = error[:,3]
    if gyro_error.shape != rr.shape or not np.isfinite(gyro_error).all():
        raise ValueError('unpaired')
    terms = dict(common=common, gyro_share=k*gyro_error, side_extra=side-k*gyro_error,
                 rear=rear, diagonal=diagonal)
    shares = {key: np.mean(rr*a) for key,a in terms.items()}
    np.testing.assert_allclose(sum(shares.values()), rr@rr/len(rr), atol=1e-12)
    return shares


def blocks(t, a):
    """Split at gaps and after 25 slots. Tail blocks retain their actual lengths."""
    dt = np.diff(t)
    if not len(t) or len(t) != len(a) or np.any(dt <= 0) or np.any(dt%(20*MS)):
        raise ValueError('grid')
    means = np.empty_like(a,dtype=float)
    for ix in np.split(np.arange(len(t)), np.flatnonzero(dt != 20*MS)+1):
        for start in range(0,len(ix),25):
            where = ix[start:start+25]
            means[where] = a[where].mean(axis=0)
    return means, a-means


def span(t, yaw):
    """Largest signed heading change in any contiguous interval up to 12 s."""
    if t.shape != yaw.shape or t.ndim != 1:
        raise ValueError('input')
    best = (0.,0,0)
    dt = np.diff(t)
    bad = ~np.isfinite(yaw)
    cut = np.flatnonzero((dt <= 0) | (dt > 10*MS) | bad[1:] | bad[:-1])+1
    for left,right in zip(np.r_[0,cut], np.r_[cut,len(t)]):
        if right-left < 2:
            continue
        theta = np.unwrap(yaw[left:right])
        stamps = t[left:right]
        earliest = np.searchsorted(stamps,stamps-12_000*MS)
        lo,hi = deque(),deque()
        for j,(first,y) in enumerate(zip(earliest,theta)):
            while lo and lo[0] < first:
                lo.popleft()
            while hi and hi[0] < first:
                hi.popleft()
            while lo and theta[lo[-1]] >= y:
                lo.pop()
            while hi and theta[hi[-1]] <= y:
                hi.pop()
            lo.append(j)
            hi.append(j)
            for i in (lo[0],hi[0]):
                delta = y-theta[i]
                if abs(delta) > abs(best[0]):
                    best = (delta,int(left+i),int(left+j))
    return best
