"""Integer packet clocks, intra-epoch only."""
import numpy as np
MS=10**6
def changes(x):
    if x.ndim!=3 or x.shape[1:]!=(16,6) or not np.isfinite(x).all():raise ValueError('MIT')
    return np.sum((x[1:]!=x[:-1]).any(axis=2)*(1<<np.arange(16)),axis=1)

def alone(t,h,mask):
    if (t.ndim!=1 or t.shape!=h.shape or t.shape!=mask.shape or t.dtype.kind!='i' or
            (np.diff(t)<=0).any() or ((mask<0)|(mask>65535)).any() or mask[0]):raise ValueError('MIT interval')
    one=np.flatnonzero((mask!=0)&(mask&(mask-1)==0))
    other=[];isolated=[]
    a=t.searchsorted(t[one]-30*MS)
    b=t.searchsorted(t[one]+20*MS,'right')
    gaps=np.r_[0,np.cumsum((np.diff(t)>4*MS)|(np.diff(h)%200!=1))]
    for i,j,k in zip(one,a,b,strict=True):
        if j<1 or k>=len(t) or gaps[k]!=gaps[j-1]:continue
        m=mask[j:k]
        if (m&~mask[i]).any():continue
        other.append(i)
        if np.count_nonzero(m)==1:isolated.append(i)
    return one,np.array(other,dtype='i8'),np.array(isolated,dtype='i8')
