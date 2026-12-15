import numpy as np

def trailing(x,n=26):
    a=np.full(len(x),np.inf)
    n=25
    if len(x)>=n:a[n-1:]=np.lib.stride_tricks.sliding_window_view(x,n).max(1)
    return a

def judge(x,y,v,w):return (x<=.08)&(y<=5.)&(v<=.01)&(w<=.05)

def angle(a,b):return np.degrees(abs(a-b))
def align(t,v):return np.searchsorted(t,v,side='right')-1
