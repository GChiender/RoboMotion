"""Full trial rescoring, captured poses and blinded, paired metrics."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import groupby
import csv,json,math,sys
import numpy as np
from s2r_driveclock import patrol_evidence as proof,patrol_tables as pt
from s2r_impulse import patrol as candidate
from s2r_impulse.segment import output
from .trial import scene,scope
from .design import BANK,load,HERE,ARMS,IDS,sha,require,write
from .closure import merge,pose,accepts,bound

def trial(folder,arm,site,strict):
    design,mode=scene.plan('ok',site)
    if strict:
        with TemporaryDirectory() as temp:
            score=Path(temp)
            scene.grade(folder,score,'ok',design)
            for name in ('单穿.csv','单穿签收.csv','单穿.json'):
                require(sha(score/name)==sha(folder/'核验'/name),'different regrade')
    rec=(candidate.measure(folder,site,design) if arm=='4' else proof.measure(folder,site,design,arm=='5.5'))
    bank=load(BANK)
    room=bank['maps'][site]
    cfg,=[r for r in bank['table'] if r['site']==site]
    geom,=folder.rglob('地图.json')
    require(load(geom)[site]==room and rec['mode']==mode==cfg['mode'],'geometry')
    r=rec['report']
    p=folder/rec['source']
    doc=load(p.with_name('review.json'))
    with np.load(p,allow_pickle=False) as z:
        plant=z['plant']
        require(len(plant)==len(z['command'])==len(z['mit']) and z['mit'].shape[1:]==(16,6)
                and np.isfinite(plant).all() and np.isfinite(z['mit']).all(),'physical record')
    final_mm,final_deg=pose(plant[-1],room['start'],0)
    key=dict(site=site,arm=arm,mode=mode)
    rows=[]
    for item in rec['stations']:
        m=pt.station(item)
        i=m['station']
        goal=doc['tasks'][item['contact']['step']]
        require(bound(goal,i,room['points'][i-1]),'wrong station')
        a,b=[int(m[k])//20-1 for k in ['at_ms','decision_ms']]
        x,y=pose(plant[a],goal[1],goal[2])
        u,v=pose(plant[b],goal[1],goal[2])
        pic=sha(p.with_name('station'+str(i)+'.png'))
        require(pic==item['event']['photo'],'wrong station photo')
        rows.append(dict(**key,station=i,photo=pic,**{k:m[k] for k in pt.STOP_FIELDS},
             truth_photo_mm=x,truth_photo_deg=y,truth_receipt_mm=u,truth_receipt_deg=v,
             truth_reached=int(u<=80 and abs(v)<=5),early_error_mm=u-m['receipt_mm']))
    require(len(rows)==r['panels'] and sum(s['approved'] for s in rows)==r['approvals'],'visits')
    row=dict(**key,device=0,shape_sha256=cfg['shape_sha256'],source=rec['source'],**r,**rec['hashes'],
        home_truth_mm=final_mm,home_truth_deg=final_deg,within_pose=sum(q['truth_reached'] for q in rows))
    row['accepted']=int(accepts(row))
    return row,rows

def group(root,site,strict):
    with scope():
        parts=[trial(root/arm/'ok'/site,arm,site,strict) for arm in ARMS]
    arms,visits=zip(*parts,strict=True)
    return merge(arms),list(arms),[r for batch in visits for r in batch]

def worker(args):return group(*args)

def save(root,records):
    orders=[x for x,y,z in records]
    runs=[r for x,y,z in records for r in y]
    visits=[r for x,y,z in records for r in z]
    require([r['site'] for r in orders]==list(IDS) and len({r['trace'] for r in runs})==96,'coverage')
    root.mkdir()
    for label,rows in [('工单',orders),('执行',runs),('到站',visits),('布局',load(BANK)['table'])]:
        output(root,label,rows)
    strat=[]
    meta={r['site']:r for r in load(BANK)['table']}
    for factor in ['all','mode','kind','family','east','order']:
        labels=sorted({m.get(factor,'all') for m in meta.values()})
        for label in labels:
            batch=[x for x in orders if meta[x['site']].get(factor,'all')==label]
            strat.append(dict(factor=factor,label=label,sites=len(batch),passed=sum(x['approved'] for x in batch),
                review='|'.join(x['site'] for x in batch if not x['approved'])))
    output(root,'分组',strat)
    def extrema(rows,key,fn):
        return fn((r[key] for r in rows if r[key] is not None),default=None)
    totals=[]
    for arm in ARMS:
        a=[r for r in runs if r['arm']==arm]
        v=[r for r in visits if r['arm']==arm]
        keys=('complete','qualified','accepted','restarts','physics_steps','exact_frames','unknown','docked','approvals','within_pose','alarm_signed','stopped500','zero_overlap')
        totals.append(dict(arm=arm,**{k:sum(r[k] for r in a) for k in keys},checks=len(v),
            pose_deg=max((abs(q['truth_receipt_deg']) for q in v),default=None),pose_mm=extrema(v,'truth_receipt_mm',max),
            loc_mm=extrema(v,'receipt_mm',max),drift_mm=extrema(v,'drift_mm',max),
            worst_home_mm=extrema([x for x in a if x['docked']],'home_truth_mm',max),
            minimum_gap_mm=extrema(a,'gap_mm',min),minimum_lead_ms=extrema(a,'body_lead_ms',min),
            non_exposures=sum(x['body_lead_ms'] is None for x in a),
            failed=[r['site'] for r in a if not r['accepted']]))
    summary=dict(sites=len(orders),layouts=532,device=False,online=False,offline_scripts=True,
        runs=len(runs),visits=len(visits),approved=sum(q['approved'] for q in orders),
        review=[r['site'] for r in orders if not r['approved']],totals=totals)
    write(root/'摘要.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:3])
    n=int(sys.argv[3])
    with ProcessPoolExecutor(n) as pool:
        save(dest,list(pool.map(worker,[(source,s,True) for s in IDS])))
