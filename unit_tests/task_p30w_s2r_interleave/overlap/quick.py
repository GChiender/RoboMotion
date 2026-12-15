from pathlib import Path
import numpy as np,csv
d=Path(__file__).parent
def read(f):
 with f.open() as fp:return list(csv.DictReader(fp))
a=read(d.parents[1]/'task_p30w_s2r_rate/gpu/正式/逐对.csv')[8:584]
for f in (d/'run').glob('*.csv'):
 b=read(f)[8:]
 x=lambda k:np.percentile([int(r[k]) for r in b],[50,95,100])/1e6
 print(f.name,'seq',len(b),'service',x('service_ns'),'wait',x('wait_ns'),'full',x('due_latency_ns'),'mismatch',sum(u[k+j]!=v[k+j] for u,v in zip(a,b) for k in ('terminal','detail') for j in ('0','2')))
