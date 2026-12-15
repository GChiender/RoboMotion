"""Post-run evidence only. The comparisons never enter route planning or motion control."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from s2r_vantage import audit as prior
from s2r_vantage.timing_check import change
from s2r_sentinel.audit import sensor
from . import study,legacy,rays
from .study import sha,require,read,load,OLD

save=prior.save
measure=prior.measure


def grade(r,arm):
    if (not r['passed'] or r['truncated'] or arm=='avoid' and not r['met_band']
          or not r['target'] and r['holds']):return 0,'review'
    return 1,'empty' if not r['target'] else 'settled' if r['episodes'] else 'outside'


def divergence(a,b,deny):
    idx=change(np.asarray(a),np.asarray(b))
    t=idx*20 if idx is not None else None
    require((deny is None and t is None) or (deny is not None and t is not None and t>=deny),'prefix')
    return t


def one(args):
    stage,root,cfg,model,key,rec=args
    site,kind,rig=key
    arm,k=kind.split('_')
    empty=arm+'_clear'+('W0' if stage=='prior' else '')
    trace=next((root/empty/rig).rglob(site+'_sr9_flat_clean/trace.npz'))
    require(load(root/empty/rig/(site+'-run.json'))['record']['trace']==sha(trace),'empty')
    def checked(path,q,s,c,z,body,log,ob,h,scan,arm,cells):
        r,t=measure(path,q,s,c,z,body,log,ob,h,scan,arm,cells)
        sensor(t,s,'wide' if stage=='prior' else 'native',0.)
        deny=r.get('deny_ms')
        cue=next((u['t'] for u in t if u['range_received'] or u['rgb'] or u['early_alarm']),None)
        require(deny==cue,'cue vs trip')
        n=len(t)
        require(n>0 and z['mit'].shape[1:]==(16,6) and np.isfinite(z['mit']).all(),'MIT')
        with np.load(trace) as ref:
            for name in ('plant','requested','command','mit','observations'):
                r['change_'+name]=divergence(z[name][:n],ref[name][:n],deny)
        with np.load(trace) as ref:
            i=np.arange(n)*20
            events=load(trace.with_name('review.json'))['events']
            at=np.array([e['ms'] for e in events])
            permits=np.array([e['permit'] for e in events])[np.searchsorted(at,i,'right')-1]
            r['graph_change']=divergence([[u['graph']] for u in t],permits[:,None],deny)
            r['change_exec']=divergence(np.asarray(ob[:n,17:18]),ref['observations'][:n,17:18],deny)
        r.update(rays.verify(root/kind/rig,site,s,c,t))
        r['chord_m']=rays.margin(body,cells)
        require(r['chord_m']<=r['band_min_m']+1.e-10,'segment')
        r.update(empty_sha=sha(trace),alarm_ms=cue,range_ms=next((u['t'] for u in t if u['range_received']),None),
             vision_ms=next((u['t'] for u in t if u['rgb'] or u['early_alarm']),None),
             primary_steps=len(z['mit']),phase='empty' if not c['target'] else
             'unmarked' if k in study.planner.EXTRA else 'lane')
        return r,t
    with patch.object(prior,'measure',checked):
        groups=prior.one(args)
    row,=groups[0]
    row['source']=root.name+'/'+row['source'].split('/',2)[2]
    require(sha(root.parent/row['source'])==row['trace'],'receipt path')
    row['accepted'],row['result']=grade(row,arm)
    row['unsigned']=len(groups[2])-row['signed']
    row['zone_clear']=int(row['band_min_m']>=.67)
    row['usable']=int(row['accepted'] and row['optical_consistency'] and (arm!='avoid' or row['chord_m']>=.67))
    row['case']=k
    return groups


def tasks(folder):
    cfg,model=study.design()
    old,_=legacy.design()
    todo=[]
    for stage,name,data in [('new','巡检',cfg),('prior','旧图',old)]:
        d=folder/name
        require(load(d/'设计.json')==data,'plan')
        for k,r in zip(data['jobs'],load(d/'回执.json'),strict=True):
            todo.append((stage,d,data,model,k,r))
    return todo,cfg,old


def photos(row,items):
    total=sum(item['signed'] for item in items)
    return row['signed']==total and (not row['strict'] or total==len(items)==3)


def matrix(folder,out,n):
    tasks0,cfg,old=tasks(folder)
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,tasks0))
    groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
    require(len(groups[0])==len(tasks0) and all(photos(part[0][0],part[2]) for part in values)
          and sum(r['episodes'] for r in groups[0])==len(groups[4]),'counts')
    out.mkdir()
    for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        save(out,name,rows)
        print(name,len(rows),flush=True)


if __name__=='__main__':matrix(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
