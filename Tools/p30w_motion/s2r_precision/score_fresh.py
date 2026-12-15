"""Audit each unseen-layout route against the fixed standard on that layout."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import fresh,verify,rooms,matrix as m
from s2r_dispatch.collate import csv_out

def scores(job):
    root,maps,cam,entry,period=job
    v=entry['mode']
    rec=entry['entry']
    with verify.calibration('drag' if v=='standard' else v):
        info,acks,resets,photos=m.score.single((root/v,maps,cam,45,rec,period))
    prior=root/'standard/45/normal'
    p=root/v/'45/normal'/info['source']
    summary,stops=verify.plantcheck(p,info['site'],'sr9','normal',v,None,paired=prior)
    info.update(summary)
    for batch in ([info],acks,resets,photos,stops):
        for row in batch:row.update(method=v)
    return info,acks,resets,photos,stops

def main(root,source,cam,dest,n):
    m.g.d.offline()
    m.routes.old.s.m.parent.route.original(cam)
    design=m.load(root/'冻结.json')
    maps=m.load(root/'地图.json')
    m.require(maps==rooms.novel(m.load(source/'全部地图.json')) and
              m.sha(root/'地图.json')==design['scene_sha'] and fresh.sources()==design['files'],'inputs')
    items=[]
    for key,ref,entry in zip(fresh.grid(maps),design['jobs'],m.load(root/'运行.json'),strict=True):
        site,v=key
        r=entry['entry']['row']
        m.require(entry==m.load(root/v/f'{site}_sr9_normal.json') and tuple(ref)==key and
              (r['site'],entry['mode'])==key and entry['calibration']==(m.optics.CAL if v=='lens'
              else m.land.CALIBRATION) and r['surface']=='DW' and r['model']=='sr9','mapping')
        items.append((root,maps,cam,entry,design['noise_ticks']))
    with ProcessPoolExecutor(n) as pool:data=list(pool.map(scores,items))
    dest.mkdir()
    for i,name in enumerate(['任务','回执','恢复','点检','连续零速']):
        rows=[e[0] for e in data] if not i else [r for e in data for r in e[i]]
        csv_out(dest/(name+'.csv'),rows)
        print(name,len(rows))
    for s in maps:print(s,maps[s]['label'],*[e[0]['reason'] for e in data if e[0]['site']==s])
    for v in fresh.VARIANTS:
        batch=[e[0] for e in data if e[0]['method']==v]
        print(v,len(batch),sum(e['strict'] for e in batch),sum(e['over_episodes'] for e in batch))
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
