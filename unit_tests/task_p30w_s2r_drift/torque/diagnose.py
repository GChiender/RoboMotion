import sys,numpy as np
from pathlib import Path
from s2r_handoff.wheel_run import series
inputs=tuple(map(Path,sys.argv[1:]))
for n,side in [('D1',0),('D1',1),('CL2',0),('CR1',0)]:
 r,b,idx,start,end=series(inputs,n,side)
 st=r['state_board_ns'];sel=(st>=start)&(st<end)
 t=st[sel];x=r['state'][sel,3::4,:]
 c=r['target_board_ns'];y=r['target'][c.searchsorted(t-5500000,'right')-1,3::4,1]
 v=x[:,:,1]; tau=x[:,:,2];pot=1.5*(y-v);err=tau-pot
 print(n,side,len(t),'max',abs(tau).max(),abs(pot).max(),abs(err).max(),'quant',np.diff(np.unique(tau)).min())
 print('errs',np.quantile(abs(err),[0,.5,.95,.99,1]))
 for j in range(10):
    take=np.arange(len(t))[10:-10]
    edge=np.flatnonzero((np.diff(y,axis=0)!=0).any(1))+1
    take=edge[(edge>10)&(edge<len(y)-10)]+j
    norm=lambda a:np.mean(a**2)**.5
    a=err[take].reshape(-1)
    mat=np.column_stack([k.reshape(-1)for k in (np.diff(v,axis=0)[take-1],np.diff(v,axis=0)[take],np.diff(y,axis=0)[take-1],pot[take])])
    w=np.linalg.lstsq(mat,a,rcond=None)[0]
    print(j,round(norm(a),4),round(norm(a-mat@w),4),np.round(w,3))
