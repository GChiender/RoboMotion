from s2r_vantage.audit import *
from collections import Counter
cfgs,model=study.design()
todo=[]
for mode in CONFIG:
    folder=HERE/'路线'/mode
    cfg=cfgs[mode]
    for s,k,a in cfg['jobs']:
        path=folder/k/a/(s+'-run.json')
        if path.exists() and (folder/k/a/(s+'-gate.json')).exists():
            todo.append((mode,folder,cfg,model,[s,k,a],load(path)))
with ProcessPoolExecutor(6) as pool:
    rows=[g[0][0] for g in pool.map(one,todo)]
print(Counter((r['layout'],r['branch'],r['passed']) for r in rows))
for r in rows:
    if not r['strict'] or not r['world_valid'] or r['intersect']:
        print(*(r[k] for k in ['layout','site','kind','strict','world_valid','reason','gap_mm','wall_mm']))
