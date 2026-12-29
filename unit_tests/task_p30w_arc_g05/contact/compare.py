from fixed_cases import rows
from pathlib import Path
from focus import ROOT
from collections import defaultdict
import numpy as np
import sys
base=rows(ROOT/'verified/focus/paired.csv')
b={(r['shape'],r['pause']):r for r in base if r['branch']=='integrated' and r['group'] in ('direct','shaped')}
all_rows=defaultdict(list)
for p in sys.argv[1:]:
    for r in rows(Path(p)):
        all_rows[r['label']].append(r)
for label,data in all_rows.items():
    if sum(int(r['good']) and not int(r['clips']) and not int(r['touch']) for r in data)<len(data): continue
    print(label)
    for sh in ("step","smooth","all"):
        d=[r for r in data if r['shape']==sh or sh=="all"]
        for key,target in [('full','rl_n'), ('smooth','rl_20n'),('four','all_n'),('error','error'),('xy','peak_xy_m')]:
            v=np.array([abs(float(r[key])) for r in d]); u=np.array([abs(float(b[r['shape'],r['pause']][target])) for r in d])
            print('%7.3f %7.3f %7.3f %2d/'%(v.max(),v.max()-u.max(),v.mean()-u.mean(),(v<u).sum()),end=" ")
        print(sh)
