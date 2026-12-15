"""Cross-validated departures from a single projective map. Diagnostic, not a position estimate."""
import cv2
import numpy as np

def blend(a,b,q):
    if not 0<=q<=1:raise ValueError('outside time bracket')
    return a+(b-a)*q

def decide(x,c):
    if any(v is None or not np.isfinite(v) for v in x):return -1
    return int(all(v>t for v,t in zip(x,c,strict=True)))

def cells(x):
    return ((x[:,0]-32)//96).astype(int)+6*((x[:,1]-24)//68).astype(int)
def angular(x,p):return x*180./p

def residual(x,y):
    """Every evaluation point is held out of its fitted mapping. Equal grid-cell votes."""
    uv=np.asarray(x,dtype=np.float64)
    dst=np.asarray(y,dtype=np.float64)
    if uv.shape!=dst.shape or uv.ndim!=2 or uv.shape[1]!=2:raise ValueError('shape')
    grid=cells(uv)
    regions=[np.flatnonzero(grid==j) for j in range(24)]
    usable=[r for r in regions if len(r)>=3]
    rec=dict(n=len(uv),cells=len(usable),h50=None,h75=None,h90=None,translation=None,raw=None,
             dx=None,dy=None,agreement=None,train_inliers=None,median_support=None)
    if len(uv)<48 or len(usable)<8:return rec
    inds=np.arange(len(uv))
    random=np.random.default_rng(35266)
    left=np.zeros(len(uv),bool)
    for j,r in enumerate(regions):left[random.permutation(r)[j%2::2]]=True
    resid=np.empty_like(uv);d=dst-uv;flat=np.empty_like(d)
    inliers=0
    for test in [left,~left]:
        if min(test.sum(),(~test).sum())<8:return rec
        h,mask=cv2.findHomography(uv[~test],dst[~test],cv2.RANSAC,1.5,maxIters=1000,confidence=.995)
        if h is None or mask.sum()<8:return rec
        inliers+=int(mask.sum())
        xh=np.c_[uv[test],np.ones(test.sum())]@h.T
        if np.any(abs(xh[:,2])<1e-9):return rec
        resid[test]=dst[test]-xh[:,:2]/xh[:,2:]
        flat[test]=d[test]-np.median(d[~test],axis=0)
    def norms(x):return np.linalg.norm(x,axis=1)
    def med(x):
        mag=norms(x)
        return [np.median(mag[r])for r in usable]
    p=med(resid)
    center=np.array([np.median(resid[r],axis=0)for r in usable])
    m=np.median(d,axis=0)
    return dict(n=len(uv),cells=len(usable),h50=float(np.median(p)),h75=float(np.percentile(p,75)),h90=float(np.percentile(p,90)),
                translation=float(np.median(med(flat))),raw=float(np.median(med(d))),dx=float(m[0]),dy=float(m[1]),
                agreement=float(np.median(norms(center)/(np.asarray(p)+1e-9))),train_inliers=inliers,
                median_support=float(np.median([len(x)for x in usable])))
