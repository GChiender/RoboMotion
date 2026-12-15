from s2r_corridor import score
from pathlib import Path
import sys
base,source,cam=map(Path,sys.argv[1:])
layouts=score.load(source/'全部地图.json')
plan=score.load(base/'冻结.json')
for site in ('P24','P04','P09'):
    res=[]
    for deg in (0,45):
        f=base/str(deg)/(site+'_sr9.json')
        if not f.is_file():continue
        v=score.single((base,layouts,cam,deg,score.load(f)['entry'],plan['noise_ticks']))
        r=v[0]
        print(site,deg,r['reason'],r['strict'],r['alarm_bound_deg'],r['true_deg'],r['terminal_deg'],r['steps'],r['reused_noise'],flush=True)
        res.append(r)
    if len(res)==2:print(score.compare(base,res),flush=True)
