import sys,numpy as np,sqlite3,csv
from pathlib import Path
from s2r_horizon.tail import csv_out
c=sqlite3.connect(sys.argv[2]);ls=[]
for s,path,stop,steps,why in c.execute("select site,path,review_ms,steps,reason from patrol_runs where method='base' and model='sr9'"):
 f=Path(sys.argv[1])/path; z=np.load(f);a=np.load(f.parent.parent/'hold.npz')['clock'][160:]; u=z['command']; x=z['plant']
 ends=np.flatnonzero(np.diff(np.r_[0,(abs(u).max(1)<1.e-10),0])).reshape(-1,2)
 for j,(i,b) in enumerate(ends):
  if b-i<30 or i==0:continue
  v=a[i:b,5:9]
  y=np.cumsum(np.mean(((v[:,[1,3]]-v[:,[0,2]])*.108/.50),axis=1)*.02)*180/np.pi
  l=np.cumsum(v.mean(axis=1)*2.16)
  psi=np.cumsum(x[i:b,12]*.02)*180/np.pi
  pos=np.linalg.norm(x[i:b,:2]-x[i,:2],axis=1)*1000
  d=dict(site=s,tick=i,last=int(why!='complete' and j==len(ends)-1),length=b-i,err=why,rot=psi[-1],dist=pos[-1],wheel=y[-1],along=l[-1],dy=y[-1]-y[4],dl=l[-1]-l[4])
  for k in [5,10,20,29,50,75,100,150]:
   for key,var in [('y',y),('l',l),('r',psi),('p',pos)]:
    d[key+str(k)]=var[k]-var[4] if len(y)>k else None
  ls.append(d)
csv_out(Path(sys.argv[3]),ls)
for k in ['rot','dist','wheel','along','dy','dl','y10','l10','y20','l20','y29','l29','r10','r20','r29','p29','y50','l50','l100','p100']:
 print(k, np.percentile([abs(a[k])for a in ls if a[k] is not None],[50,90,99,99.9,100]).round(2),' '.join(a['site']+'='+str(round(a[k],2)) for a in ls if a['last'] and a[k]!=None))
