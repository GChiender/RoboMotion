"""Exploratory check prompted by specific failures. Six slots, no cross-gap matches."""
import cv2,numpy as np
from itertools import combinations
from .tiles import change,score,detect,windows

def exact(a,b,c):
    h,w=a.shape[:2]
    merged=cv2.bitwise_or(cv2.absdiff(a,b),cv2.absdiff(b,c))
    x=3*(np.arange(16)*w//16)
    y=np.arange(12)*h//12
    peak=np.maximum.reduceat(np.maximum.reduceat(merged.reshape(h,3*w),x,axis=1),y,axis=0)
    z=peak==0
    return bool(np.any(z[:-1,:-1]&z[1:,:-1]&z[:-1,1:]&z[1:,1:]))

def earliest(values,t,limit):
    if len(values)!=len(t) or len(t)!=6:raise ValueError('six frames required')
    valid=set(windows(t))
    diff={}
    def delta(a,b):
        if (a,b) not in diff:diff[a,b]=change(values[a],values[b])
        return diff[a,b]
    for i in range(2,6):
        for j,k in combinations(range(i),2):
            if all(m in valid for m in range(j+2,i+1)):
                if detect(score(delta(j,k),delta(k,i)),limit):
                    return i,j,k
    return None
