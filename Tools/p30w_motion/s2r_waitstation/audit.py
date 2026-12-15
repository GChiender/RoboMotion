"""Compare the frozen 32 historical simulations and all new trajectories without altering either."""
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import sys,csv
import numpy as np
from s2r_station.evidence import matrix,check_stop
from s2r_wheelhold import audit as previous
from s2r_wheelhold.dispatch import REGISTER
from . import scene,light,motion
from .testview import verify_mode
from .scene import HERE,require,sha,load,G,base,DYNAMIC

def plan(k,s):
    return (light.plan if (k,s) in light.LIGHT else scene.plan)(k,s)
def table(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def series(p):
    with np.load(p) as z:
        return {k:z[k] for k in ('plant','requested','command','observations','mit')}

def reference(s):
    folder=base.HERE/'回场'
    require(sha(base.HERE/'对照/巡检.csv')==REGISTER,'previous ledger')
    r,v=previous.grade((folder,DYNAMIC,s,'audit'))
    with (base.HERE/'对照/巡检.csv').open(encoding='utf-8-sig') as f:
        old,=(z for z in csv.DictReader(f) if z['arm']==DYNAMIC and z['site']==s)
    require(old=={k:str(val) for k,val in r.items()},'historic integrity')
    p=folder/r['path'];z=series(p)
    doc=load(p.with_name('review.json'))
    measures=motion.inspect(z,doc,load(folder/r['receipt_path'])['decisions'])
    return r,z,[dict(**a,**b) for a,b in zip(v,measures,strict=True)]

def evaluate(job):
    root,k,s,regrade=job
    d,branch=plan(k,s)
    dest=root/k/s
    lamp=(k,s) in light.LIGHT
    evt='ok' if lamp else k
    if regrade:
        with TemporaryDirectory() as temp, (light.optics(k) if lamp else nullcontext()),verify_mode(k):
            score=Path(temp)
            scene.grade(dest,score,evt,d)
            for key in ('单穿.json','单穿.csv','单穿签收.csv'):
                require(sha(score/key)==sha(dest/'核验'/key),'score mismatch')
    item=matrix(dest,d)[s]
    r,v,p,rgb,entry,folder=item
    shaft=folder/(s+'-shaft.json')
    contact=folder/(s+'-contact.json')
    doc=load(p.with_name('review.json'))
    with scene.sensors(evt) as data:
        decision,checks=check_stop(dest,s,item,evt,branch)
    counts,=data
    require(sha(shaft)==entry['shaft'] and counts==load(shaft),'tachometer replay')
    decisions=load(contact)['decisions']
    z=series(p)
    x=motion.inspect(z,doc,decisions)
    grip=entry['friction'];end=int(r['end_ms'])
    require(grip['arm']==DYNAMIC and 0<grip['peak_Nm']<=.750000001 and grip['steps']==(end//20+160)*40
        and grip['checks']==(grip['steps']+30)//31 and end==len(z['plant'])*20,'physics')
    measured=[]
    for event,bound,sample in zip(checks,x,decisions,strict=True):
        i=event['station']
        rows=[val for val in counts if val['station']==i]
        require(event['delay_ms']==1400 and len(rows)<=1,'200 ms dispatch grid')
        if event['approved']:
            require(len(rows)==1 and rows[0]['reason']=='matched' and len(rows[0]['samples'])==3 and
                len(sample['samples'])==2 and all(m['rx']<=sample['decision'] for m in sample['samples']),'approved too early')
        measured.append(dict(arm=k,**event,**bound,pulses=len(rows[0]['samples']) if rows else 0,
            shaft_check=rows[0]['reason'] if rows else 'not_polled',last_rx=max((a['rx'] for a in sample['samples']),default=None)))
    ref,prior,ts=reference(s)
    limit=min(len(prior['plant']),len(z['plant']))
    for field in ('plant','requested','command','mit'):
        early=np.flatnonzero((z[field][:limit]!=prior[field][:limit]).reshape(limit,-1).any(axis=1))
        if early.size:limit=int(early[0])
    if not lamp:
        # Every legacy state, including the stop tail, must agree until the old refusal.
        common=ts[1]['decision_ms'] if s in scene.SPECIAL else min(end,ref['end_ms'])
        require(limit*20>=common and r['route']==ref['route'],'different prefix')
        if evt=='ok' and s not in scene.SPECIAL:
            require(all(r[j]==ref[j] for j in ('trace','rgb','log','stand','qualified')),'unrelated change')
    def rel(p):return str(p.relative_to(root))
    record=dict(arm=k,site=s,provider=branch,baseline=ref['origin'],old_trace=ref['trace'],old_ms=ref['end_ms'],
        old_qualified=int(ref['qualified']),same_ms=limit*20,complete=int(r['complete']),qualified=int(r['qualified']),
        panels=int(r['panels']),approvals=sum(t['approved'] for t in checks),alarm_signed=int(r['alarm_signed']),
        retries=int(r['restarts']),reason=r['reason'],duration_ms=end,steps=grip['steps'],exact_frames=int(r['exact_frames']),
        unknown=int(r['unknown']),home_mm=float(r['home_mm']),heading_deg=float(r['heading_deg']),gap_mm=float(r['gap_mm']),
        wall_m=float(r['wall_m']),review_ms=r['review_ms'],quiet_ticks=decision['disabled_ticks'] or 0,
        trace=r['trace'],rgb=r['rgb'],stand=r['stand'],log=r['log'],contact=entry['contact'],shaft=entry['shaft'],
        path=rel(p),frames_path=rel(rgb),control_path=rel(folder/(s+'-stand.npz')),review_path=rel(p.with_name('review.json')),
        contact_path=rel(contact),shaft_path=rel(shaft),device=0)
    return record,measured,ts if k=='ok' else []

def compare(root,out,n,mode='audit'):
    require(mode in ('check','audit') and 1<=n<=16,'arguments')
    jobs=scene.roster()+light.LIGHT
    with ProcessPoolExecutor(n) as pool:
        pieces=list(pool.map(evaluate,[(root,k,s,mode=='check') for k,s in jobs]))
    records,stations,old=zip(*pieces)
    checks=[r for rows in stations for r in rows]
    prev=[r for rows in old for r in rows]
    summary=[]
    for k in dict.fromkeys(r['arm'] for r in records):
        g=[r for r in records if r['arm']==k]
        totals={key:sum(r[key] for r in g) for key in ['complete','qualified','panels','approvals','alarm_signed','quiet_ticks','steps','exact_frames','unknown']}
        summary.append(dict(arm=k,runs=len(g),**totals))
    out.mkdir()
    for name,rows in [('对照',prev),('逐站',checks),('巡检',records),('成绩',summary)]:
        table(out/(name+'.csv'),rows)
    print('MATCH',mode,len(records),len(checks),len(prev))
if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
