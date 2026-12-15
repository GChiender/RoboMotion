"""Use the original independent geometry checker with the compact jobs manifest."""
import json,csv,sys
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'checkmap'))
import checkmap as ck
from verify import run,read,need
out=base/'路径复查'
out.mkdir()
rooms=ck.maps()
records=[]
for group,kind in [('main','clean'),('stress','pulse')]:
    design=json.loads((base/group/'design.json').read_text())
    for sid,t,m in design['jobs']:
        records.append(ck.analyze((base,group,'_'.join([sid,m,t,kind]),rooms[sid])))
a=[r for r,_,_ in records]
b=[s for _,p,_ in records for s in p]
c=[s for _,_,k in records for s in k]
ck.write_csv(out/'逐圈.csv',a)
ck.write_csv(out/'逐段.csv',b)
ck.write_csv(out/'三点与返程.csv',c)
(out/'地图.json').write_text(json.dumps(rooms,ensure_ascii=False,indent=2)+'\n')
d=ck.stats(a,b,c)
print({k:v for k,v in d.items() if not isinstance(v,dict)})
print('min gap',d['min_walk']['gap_mm'])
run(base,out)
baseline=read(base.parent/'复核'/'逐次.csv')
rows=read(base/'逐次.csv')
paired=[]
for r in rows:
    same=[q for q in baseline if q['name']==r['name']]
    need(len(same)==1)
    old=same[0]
    fields=['duration_ms','ack','restarts','false_ack','bad_resume','stop_ms','excursion_mm','peak_nm','brake_nm','over60_steps']
    paired.append(dict(name=r['name'],reason=r['reason'],**{t+k:v[k] for v,t in [(old,'old_'),(r,'new_')] for k in fields}))
ck.write_csv(base/'成对.csv',paired)
for key in fields:
    x,y=np.array([[float(r[t+key]) for r in paired] for t in ['old_','new_']])
    print(key,'sums',round(x.sum(),5),round(y.sum(),5),'max',x.max(),y.max(),'delta',min(y-x),max(y-x))
