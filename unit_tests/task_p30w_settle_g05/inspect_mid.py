"""Isolate the first change from rounding vs the state switch it can cause."""
import numpy as np
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import representation as rep
from boundary import Direct,Check
from check_grid import warm
from measure import ROOT,tl
import sys

def compare(job):
    cls,i,mu,mode=job
    c=list(rep.design.design())[i]
    seq,e,_=rep.plan(c)
    enc=rep.encode(seq,mode,e)
    a=warm(mu,[],cls);b=warm(mu,[],cls)
    r=[]
    for k,(v,u) in enumerate(zip(seq,enc)):
        x=a.step((0.,0.,v));y=b.step((0.,0.,u))
        c1,c2=a.controller,b.controller
        r.append(dict(cls=cls.__name__,case=i,mu=mu,mode=mode,k=k,off=k-e,cmd=v,dc=u-v,
          leg=abs(y[:12,0]-x[:12,0]).max(),rim=abs(y[12:,1]-x[12:,1]).max(),v=abs(a.data.qvel-b.data.qvel).max(),q=abs(a.data.qpos-b.data.qpos).max(),
          active=int(c2.active)-int(c1.active),guard=int(c2.guarding)-int(c1.guarding),arm=int(c2.high_rate)-int(c1.high_rate),age=c2.age-c1.age,angle=c2.angle-c1.angle,lag=c2.lag-c1.lag,integral=c2.integral-c1.integral,slow=c2.slow_mix-c1.slow_mix,decay=c2.scale-c1.scale,bias=c2.bias-c1.bias,dir=c2.direction-c1.direction))
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(6) as p:
        sets=list(p.map(compare,product([Direct,Check],[7],[.9],['above','float32','below'])))
    tl.table(ROOT/sys.argv[1],[d for rr in sets for d in rr])
    for rr in sets:
        print(rr[0]['cls'],rr[0]['mode'],[(k,next((r['off'] for r in rr if abs(r[k])>1e-5),None),round(max(abs(r[k]) for r in rr),6))for k in ('leg','rim','v','q','arm','active','guard','lag','integral','slow')])
