"""Pair continuous exposure and motion with the frozen original result."""
from pathlib import Path
import csv,sys
from contextlib import nullcontext
import numpy as np
from s2r_newaisle import assess
from s2r_newaisle.closed_metrics import geometry
from s2r_newaisle.design import write
from .scene import PREVIOUS,HERE,ARMS,IDS,sha,require,load,scope
from .zone import series,evidence

def csvrows(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))

def get(root,site,arm,design_hash,trace,condition):
    p=root/'试验'/arm/'ok'/site
    file=p/'单穿/设计.json'
    require(sha(file)==design_hash,'changed experiment')
    d=load(file)
    b,s,k=d['jobs'][0][:3]
    cfg=d['cases'][b]['cfg']['conditions'][k][s]
    require(s==site and cfg['distance']==condition and d['device'] is False,'different target')
    csv_path=p/'核验/单穿.csv'
    row,=csvrows(csv_path)
    hold,=p.rglob('hold.npz')
    f,=p.rglob('trace.npz')
    body,=p.rglob(s+'-body.npz')
    require(sha(hold)==row['peaks'] and sha(f)==trace==row['trace'] and sha(body)==row['pose'],'raw mismatch')
    with np.load(body) as z:q=z['q']
    n=(len(q)-1)//40
    with np.load(f) as z:
        cmd=z['command'][:n]
        pos=np.vstack([z['warm'][-1,:7],z['plant'][:n,:7]])
        require(np.array_equal(pos,q[::40]) and np.isfinite(cmd).all(),'sample clock')
    with np.load(hold) as z:
        v=z['peak_xy'][160:160+n]
        w=z['peak_spin'][160:160+n]
        require(np.isfinite(v+w).all() and min(v.min(),w.min())>=0,'motion evidence')
    rounded,gap=geometry(q,cfg)
    idx=np.flatnonzero(rounded)
    t=float(idx[0])*.5 if len(idx) else None
    require(t==(float(row['entry_ms']) if row['entry_ms'] else None) and abs(gap-float(row['gap_mm']))<1e-6,'old edge')
    depth,l=series(q,cfg)
    result=evidence(depth,l,(v>.01)|(w>.05),cmd.any(axis=1))
    def number(k):return int(row[k]) if row[k] else None
    info=dict(site=site,arm=arm,distance=condition,reference=cfg['reference'],appearance=cfg['reference']-3648,
        wide_ms=number('wide_ms'),near_ms=number('near_ms'),veto_ms=number('veto_ms'),resume_ms=number('resume_ms'),
        entry_round_ms=t,legacy_qualified=int(row['qualified']),gap_mm=gap,trace=trace,pose=row['pose'],**result)
    return info,cfg

def pair(old,new):
    for k in ('site','arm','design','trace','source','map','shape_sha256','tasks','route_sha'):
        if k in ('design','trace','source'):continue
        require(old[k]==new[k],'unpaired '+k)
    require(old['design']!=new['design'],'same branch')
    params=[]
    rows=[]
    for root,r,offset in ((PREVIOUS,old,1.4),(HERE,new,1.2)):
        item,cfg=get(root,r['site'],r['arm'],r['design'],r['trace'],offset)
        item['approved_old_rule']=r['accepted']
        item['qualified_depth']=int(bool(r['accepted'] and item['exposure_ok'] and item['stop_ok'] and
            r['within_pose']==r['approvals']==3 and r['home_truth_mm']<=80 and abs(r['home_truth_deg'])<=5))
        rows.append(item)
        params.append(cfg)
    require(dict(params[0],distance=1.2)==params[1],'different timing')
    return rows

def evaluate(site,strict=False):
    doc=load(PREVIOUS/'三组重评'/(site+'.json'))
    _,old,_=doc['evidence']
    with scope():
        result,group,visits=assess.group(HERE/'试验',site,strict)
    checks=[r for before,after in zip(old,group,strict=True) for r in pair(before,after)]
    return dict(site=site,result=result,group=group,visits=visits,checks=checks)
if __name__=='__main__':
    doc=evaluate(sys.argv[1],len(sys.argv)>2)
    for r in doc['checks']:
        print(*(r[k] for k in ['site','arm','distance','entry_raw_ms','peak_depth_mm','inside50_ms','body_before_ms','cross_mid','qualified_depth']))
