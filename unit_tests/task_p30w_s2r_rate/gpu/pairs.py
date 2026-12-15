from pathlib import Path
import numpy as np,csv
rows=[r for r in csv.DictReader((Path(__file__).parent/'run/逐对.csv').open()) if r['warm']=='0']
for a,b in [('splitA1','splitB1'),('splitA2','splitB2')]:
 base=[r for r in rows if r['arm']==a]
 cand=[r for r in rows if r['arm']==b]
 if not base or not cand:continue
 n=min(len(base),len(cand))
 x=np.array([int(r['service_ns']) for r in base[:n]])
 y=np.array([int(r['service_ns']) for r in cand[:n]])
 print(a,b,n,np.median(x-y)/1e6,np.percentile(x,[50,95])/1e6,np.percentile(y,[50,95])/1e6,sum(y<=50e6),sum(any(v[k+j]!=w[k+j] for k in ('detail','terminal')) for v,w in zip(base,cand) for j in ('0','2')))
