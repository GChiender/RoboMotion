import sys,numpy as np,sqlite3,csv,math,json
from pathlib import Path
from s2r_horizon.tail import csv_out
c=sqlite3.connect(sys.argv[2]);ls=[]
for s,path,stop,steps,why in c.execute("select site,path,review_ms,steps,reason from patrol_runs where method='base' and model='sr9'"):
 f=Path(sys.argv[1])/path; z=np.load(f);a=np.load(f.parent.parent/'monitor.npz')['ticks'][159:-1];u=z['command'];x=z['observations']; tasks=json.load(open(f.parent/'review.json'))['tasks']
 assert np.array_equal(a[:,0],x[:,0])
 ends=np.flatnonzero(np.diff(np.r_[0,(abs(u).max(1)<1.e-10),0])).reshape(-1,2)
 for j,(i,b) in enumerate(ends):
  if b-i<30 or i==0:continue
  _,xy,h,_=tasks[int(x[i,1])]
  y=np.rad2deg(np.unwrap((h-x[i:b,4]+np.pi)%(2*np.pi)-np.pi));dist=np.linalg.norm(x[i,2:4]-xy)*1000
  d=dict(site=s,tick=i,last=int(why!='complete' and j==len(ends)-1),length=b-i,err=why,initial=y[0],final=y[-1],maxerr=max(abs(y)),dist=dist,travel=1000*a[i:b,5].max(),close=int(abs(y[0])<=3 and dist<70))
  for k in [10,15,20,25,30,40,60]:
   d['r'+str(k)]=y[k] if len(y)>k else None
  ls.append(d)
csv_out(Path(sys.argv[3]),ls)
print(len(ls))
for k in [2.8,3,3.2,3.5,3.8,4,4.2,4.4,4.5]:print(k,len(set(a['site'] for a in ls if a['close'] and a['maxerr']>k)))
for k in [30,32,34,36,38]:print(k,len(set(a['site'] for a in ls if a['travel']>k)))
for a in ls:
 if a['last']:print(a['site'],a['tick'],np.round([a[k]for k in ['initial','final','dist','travel','r10','r15','r20','r25','r30','r40','r60']],2))
