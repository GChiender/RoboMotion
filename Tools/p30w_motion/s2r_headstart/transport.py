"""Offline arrival and pair preparation contracts. Camera index order is video0, video2."""
import numpy as np

def require(ok,why):
    if not ok:raise ValueError(why)

def order(arm,times):
    require(arm in ('A','B','C') and len(times) and all(len(p)==2 for p in times),'schedule')
    require(all(a[0]<b[0] and a[1]<b[1] for a,b in zip(times,times[1:])),'monotonic')
    return sorted((p[k] if arm=='C' else max(p),i,k) for i,p in enumerate(times) for k in range(2))

def resize(x):
    import cv2
    return cv2.resize(x,(576,320),interpolation=cv2.INTER_AREA)

def flip(x):
    return np.ascontiguousarray(x[:,::-1])

def decode(b,expected):
    import cv2,hashlib
    x=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR_RGB)
    require(x is not None and x.shape==(720,1280,3),'RGB')
    require(hashlib.sha256(b).hexdigest()==expected,'source digest')
    return x
