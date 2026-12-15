from s2r_refuge.audit import *
from s2r_refuge.study import HERE
from collections import Counter
from s2r_vantage.study import corrected
model=corrected.design()[1]
todo=[]
for stage,folder in [('prior','旧图'),('new','巡检')]:
    p=HERE/folder
    cfg=load(p/'设计.json')
    for s,k,a in cfg['jobs']:
        path=p/k/a/(s+'-run.json')
        if path.exists() and path.with_name(s+'-gate.json').exists() and (p/(k.split('_')[0]+'_clear'+('W0' if stage=='prior' else ''))/a/path.name).exists():
            todo.append((stage,p,cfg,model,[s,k,a],load(path)))
with ProcessPoolExecutor(8) as pool:rows=[v[0][0] for v in pool.map(one,todo[:19])]
for r in rows:print(*(r[k] for k in ('site','kind','reason','gap_mm','high_ms','all_still','band_min_m','result')))
