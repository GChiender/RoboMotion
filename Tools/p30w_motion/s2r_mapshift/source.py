"""Root of the map-change and odometry test."""
from pathlib import Path
import json
from s2r_obstruction.source import HERE as PRIOR,PRIOR as ATLAS,read,put,sha,require
HERE=PRIOR.parents[1]/'task_p30w_s2r_mapshift/main'
PIN='18e255d118c50a69779436e924a6c9c3bf39b5b8f0378dc42f60efa6a8cf7dbe'
MAPS=ATLAS.parent/'atlas/正式'
CASES=('stable','late','reopen','stale','drift','blind','jitter','blink')
def excluded():
    return {r['family'] for r in read(PRIOR.parent/'optic/正式/增益对照.csv')+read(PRIOR/'评估/工单.csv')}
def panel():
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN,'layer')
    used=excluded()
    selected=[]
    for row in sorted(read(MAPS/'场景.csv'),key=lambda r:r['grid_cm']):
        if row['family'] in used:continue
        used.add(row['family'])
        selected.append(row)
        if len(selected)==30:break
    require(len(selected)==30 and len({r['shape'] for r in selected})==30,'worlds')
    return selected
def load(only=None):
    scenes,plans=[json.loads((MAPS/(k+'.json')).read_text()) for k in ('几何','预案')]
    return {r['site']:(r,scenes[r['site']],plans[r['site']]) for r in (panel() if not only else read(MAPS/'场景.csv'))
        if not only or r['site']==only}
