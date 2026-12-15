"""Direct two-frame yaw, no telemetry or continuous integration supplied to registration."""
import numpy as np
import cv2

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def center(xy,d):
    """Fit central displacement in coordinates relative to optical center / 160."""
    if len(d)<18:return None,0,False
    x,y=xy.T
    a=np.column_stack([np.ones(len(x)),x,y,x*x,y*y,x*y])
    if not(np.isfinite(a).all() and np.isfinite(d).all()):raise ValueError('nonfinite')
    keep=abs(d-np.median(d))<max(6.,abs(np.median(d))*.25)
    for k in range(5):
        n=int(keep.sum())
        if n<18 or np.ptp(x[keep])<180/160 or np.ptp(y[keep])<70/160:return None,n,False
        z=a[keep]
        if np.linalg.cond(z)>150 or np.min(x[keep])>0 or np.max(x[keep])<0 or np.min(y[keep])>0 or np.max(y[keep])<0:
            return None,n,False
        beta=np.linalg.lstsq(z,d[keep],rcond=None)[0]
        if k==4:return float(beta[0]),n,True
        err=d-a@beta
        cut=max(1.2,min(4.,4.*np.median(abs(err[keep]))))
        keep=abs(err)<cut


def features(im):
    if im.shape!=(360,640):raise ValueError('dimensions')
    kp,desc=cv2.SIFT_create(nfeatures=1300,contrastThreshold=.018).detectAndCompute(im,None)
    return np.asarray([k.pt for k in kp]),desc


def matches(p,q):
    a,x=p
    b,y=q
    if x is None or y is None or min(len(x),len(y))<2:return None,0,False
    def ix(u,v):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(u,v,k=2) if m.distance<.80*n.distance}
    f,g=ix(x,y),ix(y,x)
    pairs=[(i,j) for i,j in f.items() if g.get(j)==i]
    if len(pairs)<18:return None,len(pairs),False
    i,j=np.array(pairs).T
    midpoint=((a[i]+b[j])/2-[319.5,179.5])/160.
    d=b[j]-a[i]
    use=(abs(midpoint[:,0])<1.45)&(abs(midpoint[:,1])<.88)&(abs(d[:,1])<=36.)
    return center(midpoint[use],d[use,0])


def unwrap(coarse,local):
    if not np.isfinite([coarse,local]).all():raise ValueError('invalid angle')
    wraps=round((coarse-local)/360)
    angle=local+360*wraps
    if abs(angle-coarse)>45:raise ValueError('ambiguous wrap')
    return angle


def lap_pixels(steps,i,j,part):
    if not 0<=part<=1 or not 0<=i<j<len(steps):raise ValueError('bracket')
    span=steps[i+1:j+1]
    if any(v is None or not np.isfinite(v) for v in span):return None
    return float(sum(span[:-1])+span[-1]*part)


def phases(a,b,e):
    first=a if e==2 else a-2
    last=b+3 if e==1 else b+10
    yield 'start',first,a+3
    yield 'cruise',a+3,b-3
    yield 'decel',b-3,b
    yield 'tail',b,last
    yield 'total',first,last
    yield 'main',a,b
    for j in range(b+1,last+1):
        yield 'after_%02d'%(j-b),b,j
