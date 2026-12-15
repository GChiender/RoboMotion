"""Pair all old and new maps, keeping repeats and the three fixed variants separate."""
from pathlib import Path
import sys
from collections import Counter
from s2r_dispatch.collate import csv_out,read
from .matrix import load,sha,require,OLD
from .fresh import VARIANTS

def main(root,ref):
    require(sha(ref/'SHA256SUMS')==OLD,'baseline')
    maps=load(root/'视场/45/normal/normal/bounded/地图.json')
    new=load(root/'新图/地图.json')
    old=[dict(x,method='standard') for x in read(ref/'路线审核/任务.csv') if x['deg']=='45' and x['model']=='sr9']
    for folder,method in [('视场','lens'),('阻尼','drag'),('扩测','drag')]:
        old.extend(dict(x,method=method) for x in read(root/(folder+'复核/任务.csv')))
    data=old+read(root/'新图复核/任务.csv')
    keys={(r['site'],r['method']):r for r in data}
    require(len(keys)==len(data)==240 and len(maps)==70 and len(new)==10,'pairing')
    rows=[]
    for k,v in sorted({**maps,**new}.items(),key=lambda item:int(item[0][1:])):
        out=dict(site=k,label=v['label'],cohort='new' if k in new else 'known',shape=v['hash'])
        for m in VARIANTS:
            r=keys[k,m]
            out[m]=int(r['strict'])
            out[m+'_reason']=r['reason']
            out[m+'_plant']=r['plant']
            out[m+'_trace']=r['trace']
            out[m+'_signed']=int(r['signed'])
            out[m+'_steps']=r['steps']
            out[m+'_end']=r['end_ms']
            out[m+'_home_mm']=r['home_mm']
        rows.append(out)
    require(len({s['shape'] for s in rows})==80,'duplicate')
    csv_out(root/'逐图三组.csv',rows)
    for batch in ('known','new'):
        group=[s for s in rows if s['cohort']==batch]
        print(batch,len(group),len({s[m+'_plant'] for s in group for m in VARIANTS}))
        for m in VARIANTS:
            print(m,sum(s[m] for s in group),[s['site'] for s in group if not s[m]])
    for s in rows:
        if len(set(s[m+'_reason'] for m in VARIANTS))>1:print(s['site'],*(s[m+'_reason'] for m in VARIANTS))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
