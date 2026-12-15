from pathlib import Path
from s2r_detour.score import *
from collections import defaultdict
cfg=load(HERE/'巡检/设计.json')
records=defaultdict(list)
for s,name,a in cfg['jobs']:
    p=next((HERE/k/name/a/(s+'-body.npz') for k in ('复验','巡检') if (HERE/k/name/a/(s+'-run.json')).exists()),None)
    if not p:continue
    arm,k=name.split('_')
    c=cfg['conditions'][name][s]
    if not c['target']:continue
    with patch.object(spacing,'world',truth if arm in ex.EARLY else classic),np.load(p) as z:gap=audit.geometry(c,z['q'])[5]
    records[arm].append([s,k,round(min(gap),2)])
for a,g in records.items():
 print(a,len(g),sum(q[2]<=0 for q in g),min(q[2] for q in g),[q for q in g if q[2]<=0][:5])
