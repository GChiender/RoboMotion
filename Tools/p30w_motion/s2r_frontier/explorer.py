"""Standalone explorer for the supplemental terminal policy simulations."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_settle.catalog import check,sha,relative,require
from .transfer_score import read,angles,m

def write(source,destination):
    files=check(source)
    maps=m.load(source/'screen/sync100/late/45/normal/normal/bounded/地图.json')
    cohort={}
    for file in ['联合/接近对照.csv','迁移核验/迁移.csv']:
        for r in read(source/file):
            s=r['site'];v=r['version'];model=r.get('model','sr9')
            key=('new' if model=='sr9' else 'other') if s.startswith('F') else 'past'
            if v!='screen':continue
            geometry=maps[s]
            f=source/relative(r['source']) if 'source' in r else source/'policy'/relative(r['path'])
            require(files[f]==r['trace'] and s not in cohort.get(key,{}),'trace')
            with np.load(f) as z:
                xy=z['plant'][:,:2]
                require(len(xy)*20==int(r['end_ms']),'time')
                samples=np.unique(np.r_[0:len(xy):25,len(xy)-1])
                track=np.column_stack([(samples+1)*.02,xy[samples]]).round(4).tolist()
            checks=angles(f.parent)
            plan=m.load(f.with_name('review.json'))
            accepted=[q for q in plan['replies'] if q['accepted']]
            require(len(accepted)==int(r['steps']),'progress')
            homes=geometry['start']
            cohort.setdefault(key,{})[s]=dict(site=s,label=geometry['label'],size=geometry['size'],
                walls=[b[:4] for b in geometry['boxes']],stops=[homes,*geometry['points']],track=track,
                reason=r['reason'],ok=int(r['strict']),progress=[t['ms']/1000 for t in accepted],tasks=int(r['tasks']),
                checks=[[t/1000,round(d,5),round(p,4),round(a,5)] for t,d,p,a in checks],
                signed=int(r['signed']),clearance=round(float(r['clearance_m']),4),trace=r['trace'])
    require({k:len(v) for k,v in cohort.items()}=={'new':32,'other':32,'past':124},'sets')
    raw=json.dumps(cohort,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    with destination.open('x') as out:out.write(Path(__file__).with_suffix('.html').read_text().replace('__CASES__',raw))
if __name__=='__main__':write(*map(Path,sys.argv[1:]))
