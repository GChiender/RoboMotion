"""Single-file comparison viewer. No external browser service or command path."""
from pathlib import Path
import sys,json
import numpy as np
from .catalog import MOTION,PRIOR,sha,relative,require
from s2r_dispatch.collate import load,read


def write(root,dest):
    folder=root/MOTION
    maps=load(folder/'视场/45/normal/normal/bounded/地图.json')
    maps.update(load(folder/'新图/地图.json'))
    tasks=[]
    for r in read(root/PRIOR/'路线审核/任务.csv'):
        if r['model']=='sr9' and r['deg']=='45':
            tasks.append((r,'standard',root/PRIOR/'双向对照'))
    for group,method in [('视场','lens'),('阻尼','drag'),('扩测','drag'),('新图',None)]:
        for r in read(folder/(group+'复核/任务.csv')):
            tasks.append((r,method or r['method'],folder/group if method else folder/group/r['method']))
    labels=['standard','lens','drag']
    lookup={v['site']:v for v in read(folder/'逐图三组.csv')}
    items=[]
    for r,method,base in tasks:
        pair=lookup[r['site']]
        require(pair[method+'_trace']==r['trace'] and pair[method]==r['strict'] and pair[method+'_reason']==r['reason'],'group')
        place=maps[r['site']]
        p=base/'45/normal'/relative(r['source'])
        h=load(p/'result.json')
        sub=p/relative(h['name'])
        require(sha(sub/'trace.npz')==r['trace'] and sha(sub/'review.json')==h['decision'],'evidence')
        report=load(sub/'review.json')
        with np.load(sub/'trace.npz') as z:xy=np.vstack([z['warm'][-1,:2],z['plant'][:,:2]])
        signed={e['id']:e['ms'] for e in report['replies'] if e['accepted']}
        points=[[a['station'],a['ms'],signed.get(a['action_id'])] for a in report['checks']]
        alarms=[s['ms'] for s in report['events'] if s['status']=='REVIEW']
        at,back=(report['restarts'][0][:2] if report['restarts'] else (None,None))
        end=int(r['end_ms'])
        require(end==20*(len(xy)-1) and int(r['steps'])==len(signed),'duration')
        times=sorted(set(range(0,end,400))|{end}|set(signed.values())|set(alarms[:1])
                     |{x[1] for x in points}|({at,back} if at is not None else set()))
        ticks=np.array(times)//20
        require((ticks*20==times).all(),'sample time')
        route=np.column_stack([times,np.rint(1000*xy[ticks])]).astype(int).tolist()
        items.append(dict(site=r['site'],model=r['model'],angle=labels.index(method),method=method,reason=r['reason'],
            ok=int(r['strict']),total=int(r['tasks']),acks=list(signed.values()),panels=points,
            distance=round(float(r['distance_m']),2),end=end,at=at,back=back,review=alarms[0] if alarms else None,
            repeated=bool(int(r['reused_noise'])),home=round(float(r['home_mm']),1),route=route))
    require(len(maps)==80 and len(items)==len({(e['site'],e['method']) for e in items})==240,'cases')
    data=json.dumps(dict(maps=maps,runs=items),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template=Path(__file__).with_suffix('.html').read_text()
    require('<' not in data and template.count('@@DATA@@')==1,'safe embedding')
    with dest.open('x',encoding='utf8') as f:f.write(template.replace('@@DATA@@',data))
    print('bytes',dest.stat().st_size,'sha256',sha(dest))
if __name__=='__main__':write(*map(Path,sys.argv[1:]))
