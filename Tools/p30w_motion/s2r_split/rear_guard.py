"""Replay the archived same-side and period evidence without changing protection."""
import numpy as np
from s2r_interleave.repeat import capture
from s2r_unified.guard import Evidence

def summarize(records,payload):
    if len(records)!=len(payload):raise ValueError('delivery vs image count')
    monitor=Evidence()
    data=[]
    history=[]
    for row,pair in zip(records,payload):
        _,seq,t,x,y,a=row[:6]
        armed=bool(row[10])
        current=capture(monitor,history,int(seq),int(t),x,y,a,pair,armed)
        data.append((*current[:4],int(armed),*current[4:]))
    return np.array(data,dtype=int)

def repeat_span(values,i):
    left=right=i
    while left and values[left-1]==values[i]:left-=1
    while right+1<len(values) and values[right+1]==values[i]:right+=1
    return left,right

def timing(r,a,b):
    q=r[a:b+1]
    if not 0<=a<b<len(r) or not (np.all(np.diff(q[:,1])==1) and np.all(np.diff(q[:,[0,2]],axis=0)>0)):
        raise ValueError('invalid or discontinuous window')
    diff=q[-1]-q[0]
    moving=np.linalg.norm(diff[3:5])>.01*diff[2]/1000 or abs(diff[5])>.05*diff[2]/1000
    return int(diff[0]),int(q[-1,1]),int(moving)
