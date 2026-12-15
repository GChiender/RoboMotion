"""Offline pairwise luma-quantization consistency, independent of source annotations."""
from io import BytesIO
from typing import NamedTuple

from PIL import Image
from s2r_unified.real_run import cv2, np

BASIS = cv2.dct(np.eye(8, dtype='f'), flags=cv2.DCT_ROWS).T.copy()
COUNT = 30 * 53 * 64


class Sketch(NamedTuple):
    center: np.ndarray
    step: np.ndarray


def extract(jpeg):
    """Only the baseline 720p JPEG format used by these logs is supported."""
    with Image.open(BytesIO(jpeg)) as src:
        if (src.format != 'JPEG' or src.size != (1280,720) or src.mode not in ("RGB","L")
                or src.layer[0][0] != 1 or src.info.get('progressive')):
            raise ValueError('unsupported P30W JPEG')
        step = np.asarray(src.quantization[src.layer[0][3]], dtype='f').reshape(8,8)
    if np.min(step) < 1 or np.max(step) > 255 or not jpeg.endswith(b'\xff\xd9'):
        raise ValueError('bad JPEG table or end')
    y = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if y is None or y.shape != (720,1280):
        raise ValueError('bad grayscale')
    cells = y.reshape(90,8,160,8)[1::3,:,1::3,:].transpose(0,2,1,3)
    coeff = BASIS @ (cells.reshape(-1,8,8).astype('f') - 128) @ BASIS.T
    return Sketch(np.rint(coeff/step)*step, step)


def conflicts(left, right):
    """Count sampled quantization intervals separated by more than 0.6 units."""
    mismatch = np.abs(left.center-right.center) > (left.step+right.step)*0.5 + 0.6
    return int(np.count_nonzero(mismatch))


def compatible(n):
    return 0 <= n and n*10000 <= 3*COUNT


class Monitor:
    """Create a new monitor per epoch. Exactly two consecutive compatible edges."""
    def __init__(self):
        self.prev = None
        self.counts = (-1,-1)

    def add(self, seq, times, pair):
        if len(times) != 2 or len(pair) != 2:
            raise ValueError('require two cameras')
        last = self.counts
        self.counts = (-1,-1)
        if self.prev is not None:
            n, stamps, prior = self.prev
            if n+1 == seq and all(0 < a-b < 150_000_000 for a,b in zip(times,stamps)):
                self.counts = tuple(conflicts(x,y) for x,y in zip(pair,prior))
        self.prev = seq, tuple(times), tuple(pair)
        return tuple(compatible(x) and compatible(y) for x,y in zip(last,self.counts))
