"""Pure pairwise camera-content evidence. No actuator or network dependencies."""
import numpy as np

MS = 1_000_000
MIN_AMPLITUDE = 4.0
MIN_COACTIVE = 512
FREQUENCIES = [(0,1),(1,0),(1,1),(0,2),(2,0),(1,2),(2,1),(3,0),(0,3),(2,2)]


def _basis():
    """Low-order DCT-II AC basis. Never retain image thumbnails or DC level."""
    cos = np.cos(np.pi * np.outer(np.arange(8), np.arange(8)+.5)/8) / 2
    cos[0] /= np.sqrt(2)
    return np.stack([np.outer(cos[u], cos[v]).flatten() for u,v in FREQUENCIES], axis=1).astype(np.float32)


BASIS = _basis()


def extract(image):
    """Take one 8x8 block per 16x16, spread over the sensor plane."""
    if image.shape != (720,1280) or image.dtype != np.uint8:
        raise ValueError('expected 720x1280 grayscale array of bytes')
    blocks = image.reshape(45,16,80,16)[:, :8, :, :8].transpose(0,2,1,3)
    ac = blocks.reshape(3600,64).astype(np.float32) @ BASIS
    return (ac>=MIN_AMPLITUDE).astype(np.int8) - (ac<=-MIN_AMPLITUDE).astype(np.int8)


def measure(a,b):
    """Conditional reversal rate. Erased AC terms are not counted as evidence."""
    product = a*b
    n = int(np.count_nonzero(product))
    flips = int(np.count_nonzero(product<0))
    return dict(flip=flips,active=n,rate=flips/n if n>=MIN_COACTIVE else None)


def signal(rate, threshold, t, h, age):
    """Use only local timestamp deltas and pair features. 'none' does not prove freshness."""
    if t <= 0 or h <= 0:
        return 'clock'
    if not 0 <= age <= 250*MS:
        return 'old_image'
    if t > 150*MS:
        return 'gap'
    if rate is None:
        return 'sparse'
    return 'suspicious' if rate < threshold else 'none'


def fit(rates):
    """One half the lowest valid normal stationary rate. Never fit on injection labels."""
    values = [v for v in rates if v is not None]
    return .5 * min(values)
