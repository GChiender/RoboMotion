from s2r_firstdiv.closed import prepare,construct,STEP,arm_tape,ref,replay,digest
from s2r_legspeed.effort_plant import *
from s2r_hipphase.plant_math import sample
x=prepare();w=x.world
ids=ref.rec.sim.verify_model(w.model,ref.AXES)
for s,k in zip(x.sg,np.flatnonzero(x.mode&~np.r_[True,x.mode[:-1]]),strict=True):
 b=int(x.st[k]);cut=b-3*STEP;grid=np.arange(cut,b+480*MS,STEP,dtype=np.int64);seed,sig=construct(x,cut);tape=arm_tape('record',cut,grid,x.tx,x.u,None,None)
 for arm in ARMS[:-2]:
    u=request(arm,grid,x.tx,x.u,tape)
    r=integrate(arm,w,seed,ids,u,grid-b,None)
    j,k=sample(x.jt,b,b+480*MS,grid)
    v=(r.h[k,26:]-x.j[j,:,1]).reshape(-1,4,4)
    if arm=='raw':
      print(r.err,r.nerr,r.aerr,digest(*replay(w,seed,u))==digest(r.h,r.tau))
    print(s['clip'],arm,*[np.sqrt((v[:n]**2).mean(axis=(0,2))).round(3) for n in [10,60,240]],flush=True)
