"""Veto inconsistent summaries, even when the backing file hashes still match."""
from pathlib import Path
import json
import numpy as np
from s2r_sameworld.audit import load,one,output
from s2r_continuum.core import read
from .source import HERE,PRIOR,sha
from . import score,queue,timing

def confirm(x,label):
    if not x:raise ValueError(label)

def controls(obs,req,cmd):
    confirm(all(np.isfinite(v).all() for v in (obs,req,cmd)),'nonfinite signal')
    permit=obs[:,17]>0
    veto=(obs[:,7]+obs[:,11]+obs[:,18]>0)|(obs[:,9]*obs[:,10]*obs[:,19]==0)
    confirm(not (permit & veto).any() and not req[~permit].any(),'permission')
    before=np.vstack([np.zeros(3),cmd[:-1]])
    limit=np.array([.02,.02,.04])
    confirm(np.allclose(cmd,before+np.clip(req-before,-limit,limit),atol=1e-12,rtol=0),'unrequested change')

def expires(stamp,err):
    return ((stamp-err+230000000)//20000000+1)*20

def packet(groups,arm,site):
    confirm(len(groups)==7 and all((r['arm'],r['site'])==(arm,site) for group in groups for r in group),'group identity')
    [s],orders,visits,axes,[cam],[pose],[seam]=groups
    closed=sum(j['complete'] for j in orders)
    pending=s['dispatch']==0
    confirm(len(orders) in (1,2) and [j['job'] for j in orders]==list(range(1,len(orders)+1))
        and len(set(j['session'] for j in orders))==len(orders) and s['complete']==closed
        and score.classify(closed,pending,s['reason'])==s['outcome']
        and s['stations']==sum(r['accepted'] for r in visits)==sum(x['stations'] for x in orders)
        and len(visits)==s['captures'] and len(axes)==16*len(orders)
        and orders[-1]['end_ms']==s['end_ms'] and (s['first_ms'] is not None)==bool(orders[0]['complete'])
        and (len(orders)==2)==(s['dispatch']==1),'false completion')
    for order in orders:
        n=order['job']; subset=[v for v in visits if v['job']==n]
        seen=[v['station'] for v in subset if v['accepted']]
        confirm(seen==list(range(1,order['stations']+1)) and len(seen)<=3
            and len({v['axis'] for v in axes if v['job']==n})==16
            and (not order['complete'] or (len(seen)==3 and order['acks']==order['steps']
                and order['endpoint_mm']<=80 and abs(order['endpoint_deg'])<=5)),'station or return proof')
    confirm(len({v['pixels'] for v in visits})==len(visits) and s['trace']==pose['trace_sha']==cam['trace_sha']
        and cam['pixels']==2*cam['pairs'] and cam['delivered']==pose['received'] and
        cam['trajectory_ticks']==pose['ticks']==s['ticks'] and s['boundary']==seam['boundary_count'],'imagery or pose')

def audit():
    from .merge import NAMES
    old={x['site']:x for x in queue.approved(PRIOR) if x['arm']=='normal'}
    rows=[]
    for arm,site in score.SUITE:
        groups=load(HERE/'逐场'/(arm+'_'+site+'.json'))
        packet(groups,arm,site)
        s=groups[0][0]
        confirm(s['old_complete']==int(old[site]['complete']) and s['route']==old[site]['route'],'prior')
        folder=score.SRC/arm/'normal'/site
        trace=one(folder,'trace.npz')
        confirm(sha(trace)==s['trace'],'changed telemetry')
        with np.load(trace) as z,np.load(one(folder,'hold.npz')) as h:
            controls(z['observations'],z['requested'],z['command'])
            confirm(all(np.isfinite(h[k]).all() for k in ('peak_spin','peak_xy')),'feedback')
        if arm=='cut':
            _,stamp,_,_,_,delta=timing.tables(timing.OUT/'截断.csv')[-1]
            confirm(s['fault_ms']==expires(stamp,delta) and s['outcome']=='image_deadline','expiration')
        if site=='V708' and arm=='full':
            q=load(HERE/'自动/调度.json')
            confirm(q['summary']==s and q['status']==('COMPLETED' if s['complete']==2 else 'REVIEW')
                and q['code']==sha(Path(queue.__file__)) and q['rule']==sha(HERE/'排班.md'),'automatic evidence')
        rows.append(groups)
    for name,column in zip(NAMES,zip(*rows,strict=True),strict=True):
        real=read(HERE/'评估'/(name+'.csv'))
        expected=[{k:'' if v is None else str(v) for k,v in r.items()} for group in column for r in group]
        confirm(real==expected,'changed table '+name)
    return dict(cases=len(rows),ticks=sum(g[0][0]['ticks'] for g in rows))
if __name__=='__main__':print(audit())
