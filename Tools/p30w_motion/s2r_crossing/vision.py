"""Fixed orthographic camera. RGB input only. A warning is not permission to move."""
from collections import deque
import numpy as np

SHAPE=(96,160,3)
SCALE=32  # pixels/m

def crop(frame):
    if not isinstance(frame,np.ndarray) or frame.shape!=SHAPE or frame.dtype!=np.uint8:
        raise ValueError('expected calibrated RGB')
    return frame[36:60].astype(np.int16)

class Observer:
    def __init__(self,reference):
        self.ref=crop(reference)
        self.track=deque(maxlen=4)
        self.last=None

    def sample(self,t_ms,rgb):
        if type(t_ms)!=int or (self.last is not None and t_ms<=self.last):
            raise ValueError('clock')
        if self.last is None or t_ms-self.last!=50:
            self.track.clear()
        self.last=t_ms
        changed=np.abs(crop(rgb)-self.ref).max(2)>=24
        ys,xs=np.nonzero(changed)
        n=len(xs)
        if n<18 or n>185 or xs.max()-xs.min()>14:
            self.track.clear()
            return dict(warning=0,quality='uncertain' if n>=18 else 'ok',pixels=n,col_px=None)
        x=float(xs.mean()-79.5)
        self.track.append(x)
        inward=(len(self.track)==4 and abs(self.track[0])-abs(x)>=1.5
                and all(abs(u-v)<=4 for u,v in zip(self.track,list(self.track)[1:])))
        return dict(warning=int(abs(x)<=.85*SCALE or inward),quality='ok',
                    pixels=n,col_px=round(x,4))
