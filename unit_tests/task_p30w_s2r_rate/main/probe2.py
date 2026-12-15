from s2r_pairpath.window import original
from s2r_camloop.boot_source import cameras
import numpy as np
p,s=original()
b=cameras('B')['video2',1]['frames'][6:]
for skip in [2,1]:
 for lane in [2,3,4]:
  for tx in [None,20,10]:
   n=0;worst=1000;prior=-104.002188;end=-1e8;avail=[end]*lane;j=-1
   for i,(z,f,r,d,t,m) in enumerate(p.tolist()*4):
    # synthetic first rear origin
    k=i*skip
    cf=(b[k%857,1]-b[0,1]+(b[-1,1]-b[0,1])*(k//857)-5255000)/1e6
    cr=cf+(r-f)/1e6
    q1=(b[k%857,2]-b[k%857,1])/1e6
    q2=(b[(k+1)%857,2]-b[(k+1)%857,1])/1e6
    rx=max(cf+q1,cr+q2)+((t-d-s[i%5294])/1e6 if tx is None else tx)
    l=avail.index(min(avail))
    avail[l]=max(rx,avail[l])+s[i%5294]/1e6
    end=max(avail[l],end+20)
    if end>prior+250-((prior+250)%20):
     n+=1
     if n==1:j0=(i,cf) 
    w=prior+230-end
    if i and w<worst:worst=w;j=z
    prior=cf-m/1e6
   print(skip,lane,tx,n,round(worst,2),j,j0 if n else None)
