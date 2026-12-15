import numpy as np,csv,sys,json,math,hashlib
from pathlib import Path
o=Path(sys.argv[1]);rows=[]
with (o/'延续/追加停稳.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
for x in r:
 d=json.loads((o/x['group']/x['name']/'review.json').read_text())
 p=o/'延续'/(x['group']+'_'+x['name']+'.npz')
 assert x['sha']==hashlib.sha256(p.read_bytes()).hexdigest()
 a=np.load(p)['pose_rates']
 assert len(a)==1531 and np.max(np.hypot(a[:,7],a[:,8]))<=.01 and np.max(abs(a[:,12]))<=.05
 w,c,q,z=a[:,3:7].T
 h=np.arctan2(2*(w*z+c*q),1-2*(q*q+z*z))
 err=np.degrees(np.abs((h-d['tasks'][len(d['replies'])][2]+np.pi)%(2*np.pi)-np.pi))
 rows.append(dict(group=x['group'],name=x['name'],first=float(err[0]),last=float(err[-1]),peak=float(err.max()),
           first_gt5_ms=int(np.flatnonzero(err>5)[0])*20 if np.any(err>5) else None))
 if np.any(err>5):print(rows[-1])
dest=o/'延续/相对目标角.csv'
if dest.exists():
 with dest.open(encoding='utf-8-sig') as f:assert list(csv.DictReader(f))==[{k:'' if v is None else str(v) for k,v in x.items()} for x in rows]
else:
 with dest.open('x',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
