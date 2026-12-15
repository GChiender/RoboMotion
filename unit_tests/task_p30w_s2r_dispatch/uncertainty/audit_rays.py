"""Re-render selected virtual depth samples. Counterfactual jitter is never used as a measurement."""
from pathlib import Path
import sys,csv,json
import numpy as np
from s2r_jointloop.land_camera import render

d=Path(sys.argv[1]).parent
maps=json.loads((d/'全图制动01/地图.json').read_text())
with (d/'整场复核01/路径/逐圈.csv').open(encoding='utf-8-sig') as f:trials=list(csv.DictReader(f))
errors=[];dropped=0;frames=0;potential=0
for r in trials:
    path=d/r['trace']
    with np.load(path) as z:
        plant=z['plant']
        ranges=z['ranges']
    log=json.loads(path.with_name('review.json').read_text())
    for rec,dep in zip(log['replies'],ranges,strict=True):
        stamp=rec['ms']-100
        params=(maps[r['id']],stamp,plant[stamp//20-1,:7])
        measured=render(*params)['depth_mm']
        ideal=render(*params,noise=False)['depth_mm']
        assert np.array_equal(dep,measured), (r['id'],r['model'],stamp)
        valid=(dep>0)&(ideal>0)
        dropped+=((dep==0)&(ideal>0)).sum()
        potential+=(ideal>0).sum()
        errors.extend(dep[valid].astype(int)-ideal[valid].astype(int))
        frames+=1
print('matching frames',frames,'shape',dep.shape,'valid pairs',len(errors),'missing',dropped,'from',potential,'missing%',100.*dropped/potential,'p95 absolute mm',np.percentile(np.abs(errors),95),'max',max(abs(x) for x in errors))
