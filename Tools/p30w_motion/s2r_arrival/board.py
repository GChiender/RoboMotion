"""A self-contained trajectory viewer. Data is embedded, no network or control bindings."""
import json,sys
from pathlib import Path
import numpy as np
from .batch import m,require,read
from .store import ROOT
from s2r_settle.catalog import relative
def write(o,dest):
    root=o/ROOT
    maps=m.load(root/'提前修正/simA/sync100/late/45/normal/normal/bounded/地图.json')
    new=m.load(root/'双地面/设计.json')['sites']
    maps={**maps,**new}
    groups={};traces={}
    for r in read(root/'对比/完整记录.csv'):
        site=r['site'];tag='C' if r['timing']=='C' else 'B' if r['model']=='fit1' else 'W' if r['surface']=='W' else site[0]
        v=r['variant'];digest=r['trace']
        f=o/relative(r['source'])
        require(f.resolve().is_relative_to(o.resolve()) and m.sha(f)==digest,'source')
        with f.with_name('review.json').open() as src:review=json.load(src)
        accepted=[a['ms'] for a in review['replies'] if a['accepted']]
        require(len(accepted)==int(r['steps']) and review['reason']==r['reason'],'receipts')
        if digest not in traces:
            with np.load(f) as z:
                p=z['plant'][:,:2]
                require(20*len(p)==int(r['end_ms']),'trace length')
                ix=np.unique(np.r_[0:len(p):25,len(p)-1])
                traces[digest]=np.column_stack([(ix+1)*20,np.rint(p[ix]*1000)]).astype(int).tolist()
        rec=groups.setdefault(tag,{}).setdefault(site,{})
        require(v not in rec,'duplicate')
        rec[v]=dict(t=digest,a=accepted,q=int(r['tasks']),s=int(r['signed']),ok=int(r['strict']),why=r['reason'],
                    gain=int(r['recovered'])-int(r['lost']),changed=r['change'],fresh=int(r['run']),
                    angle=round(float(r['min_deg']),4) if r['min_deg'] else None,
                    pos=round(float(r['min_mm']),2) if r['min_mm'] else None,
                    home=round(float(r['home_mm']),2) if r['home_mm'] else None)
    require(len(maps)==168 and len(traces)==443 and sum(len(u) for a in groups.values() for u in a.values())==849,'display coverage')
    data={'maps':maps,'sets':groups,'traces':traces}
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with dest.open('x') as destfile:destfile.write(Path(__file__).with_suffix('.html').read_text().replace('__RECORDS__',raw))
if __name__=='__main__':write(*map(Path,sys.argv[1:]))
