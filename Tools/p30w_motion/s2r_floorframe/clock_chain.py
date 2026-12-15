"""Bounds on packet times. A held value does not prove a new sensor acquisition."""
import numpy as np
from bisect import bisect_left,bisect_right
from collections import defaultdict
def match(x,y,r):
    if r<=0 or any(b[0]<=a[0] for a,b in zip(x,x[1:])):raise ValueError('timestamps')
    d=defaultdict(list)
    for j,(t,value) in enumerate(x):d[value].append((t,j))
    out=[]
    for q,value in y:
        seq=d.get(value,[])
        left=bisect_left(seq,(q-r,-1))
        right=bisect_right(seq,(q+r,len(x)))
        out.append(-1 if left==right else -2 if right>left+1 else seq[left][1])
    return np.array(out,dtype='i8')

def runs(u):
    return np.r_[0,np.flatnonzero(np.any(u[1:]!=u[:-1],axis=1))+1]

def lag_range(t,u,q,y):
    """Conditional interval for the same sequence of value runs and fixed hold delay."""
    if (len(t)!=len(u) or len(q)!=len(y) or not len(t) or not len(q) or
            min(np.diff(t))<=0 or min(np.diff(q))<=0):raise ValueError('clock')
    a,b=runs(u),runs(y)
    if not np.array_equal(u[a],y[b]):raise ValueError('mixed values')
    lower=max(0,max(q[b[1:]-1]-t[a[1:]]+1,default=0))
    upper=min(q[b]-t[a])
    if lower>upper:raise ValueError('incompatible')
    for delay in (lower,upper):
        idx=t.searchsorted(q-delay,'right')-1
        if idx[0]<0 or not np.array_equal(u[idx],y):raise ValueError('boundary')
    return int(lower),int(upper)

def bracket(t,event):
    i=t.searchsorted(event)
    return (int(i-1),int(i)) if 0<i<len(t) else None

def fresh(x,y,start,end,h):
    if not (0<=start<=end<=len(y)==len(x) and h>0):raise ValueError('bounds')
    seen=set()
    for j in range(start,end):
        if y[j]<h:break
        seen.add(tuple(x[j]))
        if len(seen)==3:return j
    return None
