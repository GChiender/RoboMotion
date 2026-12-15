"""Self-contained route and step diagnostics generated only from recovered evidence."""
from pathlib import Path
import sys,json
from s2r_mission.branch import read,m,require
from .trials import TARGET,ARMS
from .reasons import bounds


def payload(root):
    base=root/TARGET
    grouped={}
    maps=m.load(base/'任务/地图.json')
    for row in read(base/'对照/地图.csv'):
        if row['model']!='sr9':continue
        s=row['site']
        geom=maps[s]
        require(row['shape']==geom['hash'],'geometry')
        grouped[s]=dict(id=s,label=row['layout'],batch=row['batch'],tasks=int(row['tasks']),
            n=int(row['n']),size=geom['size'],boxes=geom['boxes'],start=geom['start'],points=geom['points'],
            challenge=geom['challenge'],methods={a:dict(ok=int(row[a+'_strict']),end=row[a+'_reason'],
              signed=int(row[a+'_signed']),steps=int(row[a+'_steps']),rows={}) for a in ARMS})
    for r in read(base/'核验/逐步.csv'):
        if r['model']!='sr9':continue
        mtd=grouped[r['site']]['methods'][r['method']]
        k=int(r['step'])
        mtd['rows'][k]=[int(r['inspect']),int(r['changed_ticks']),int(r['previous'] or '0'),int(r['ms']),
           round(float(r['yaw_deg']),4),round(float(r['err_mm']),2),round(float(r['target_x']),5),
           round(float(r['target_y']),5),int(r['accepted'])]
    for r in bounds(root):
        if r['model']=='sr9':
            grouped[r['site']]['methods'][r['method']]['alarm']=r
    require(len(grouped)==124,'sites')
    return sorted(grouped.values(),key=lambda r:int(r['id'][1:]))


def write(root,out):
    data=json.dumps(payload(root),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    with out.open('x',encoding='utf-8') as f:f.write(Path(__file__).with_name('viewer.html').read_text().replace('__DATA__',data))


if __name__=='__main__':write(*map(Path,sys.argv[1:]))
