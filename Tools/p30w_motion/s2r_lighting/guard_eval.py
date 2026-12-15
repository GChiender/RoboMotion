"""Single-frame candidate for offline study only. A non-zero vote is never released."""
import numpy as np


LIMIT = 28
OPTIONS = (20, 24, 28)


def score(rgb):
    """Largest support for a strong lateral seam in a 32-row window near either edge."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (54, 96, 3) or rgb.dtype != np.uint8:
        raise ValueError('RGB')
    # k is the number of columns outside the tested boundary, 4 through 16 inclusive.
    # Reverse the right band and combine the two sides before measuring the steps.
    bands = np.stack((rgb[:, 2:18], rgb[:, -3:-19:-1]), axis=1).astype(np.int16)
    d = np.abs(np.diff(bands, axis=2)).max(axis=-1)
    mid = d[:, :, 1:-1]
    neighbors = np.maximum(d[:, :, :-2], d[:, :, 2:])
    support = (mid >= 24) & (mid >= 2*neighbors + 6)
    # Require a low horizontal spread toward the edge, even if rows vary vertically.
    border = np.stack((rgb[:, :4], rgb[:, -4:]), axis=1)
    support &= (np.ptp(border, axis=2).max(axis=-1) <= 8)[:, :, None]
    prefix = np.zeros((55, 2, 13), dtype=np.int16)
    np.cumsum(support, axis=0, out=prefix[1:])
    return int((prefix[32:] - prefix[:-32]).max())


def flag(rgb, baseline):
    if type(baseline) is not int or baseline not in (0, 1, 2):
        return 2
    if baseline:
        return baseline
    if not isinstance(rgb, np.ndarray) or rgb.shape != (54, 96, 3) or rgb.dtype != np.uint8:
        return 2
    return 2 if score(rgb) >= LIMIT else 0


def choose(records):
    """C only. Lexicographic: minimize original triggers, maximize added coverage."""
    def key(cut):
        return (sum(x >= cut for orig, _ in records for x in orig),
                -sum(x >= cut for _, injected in records for x in injected), -cut)
    return min(OPTIONS, key=key)
