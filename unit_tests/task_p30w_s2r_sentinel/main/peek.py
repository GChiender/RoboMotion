from s2r_sentinel.audit import *
from collections import Counter
root=HERE/'巡检'
cfg=load(root/'设计.json')
model=study.base.corrected.design()[1]
todo=[]
for s,k,a in cfg['jobs']:
    p=root/k/a/(s+'-run.json')
    if p.exists() and (p.parent/(s+'-gate.json')).exists():
        todo.append(('new',root,cfg,model,[s,k,a],load(p)))
with ProcessPoolExecutor(8) as pool:
    rows=[g[0][0] for g in pool.map(one,todo)]
print(Counter((r['sensor'],r['reason'],r['accepted']) for r in rows))
for r in rows[:22]:
    print(*[r[k] for k in ('site','kind','early_ms','reserve_ms','two_pass','overlap_ms','reason','accepted')])
