import sys
from pathlib import Path
from s2r_arrival import batch as b,evaluate as e
o,kt=map(Path,sys.argv[1:]);rows=b.base(o);maps,model,meta=b.run.setup(o)
new=b.train.load(kt/'训练')
for name in ['提前修正','停车补偿']:
 d=kt/name
 a=b.m.load(d/'冻结.json')
 for case in a['cases']:
    site,dy=case['site'],case['model']
    if site not in ('P04','P46','P69','F01','P11','F07'):continue
    if case['execute'] and not (d/b.channel(dy)/(site+'.json')).is_file():continue
    print(name,site,dy,case['execute'],flush=True)
    q=e.score((o,d,maps,model,new,meta,rows[(site,dy)],case,a['variant']))
    print(q[0][0]['reason'])
