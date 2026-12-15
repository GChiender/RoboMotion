"""Audit all failures from the original graph event chain, including post-latch motion."""
from pathlib import Path
from s2r_mission.branch import read,csv_out
from s2r_impact.run import require,sha
import json,sys
import numpy as np

def review(folder,r):
    file=folder/r['source']
    require(file.resolve()==file and file.is_relative_to(folder) and sha(file)==r['trace'],'source')
    log=json.loads(file.with_name('review.json').read_text())
    events=log['events']
    start=next(e['ms'] for e in events if e['status']=='ACCEPTED')
    locked=[e for e in events if e['status']=='REVIEW']
    t=locked[0]['ms']
    expected=log['reason']
    require(r['reason']==expected and expected in ('hold_timeout','action_timeout') and
        locked==[e for e in events if e['ms']>=t] and not log['replies'] and not log['checks'],'incomplete')
    require(all(set(e['effects'])>={'STOP','ALERT'} and not e['permit'] for e in locked),'unlatched')
    hold=expected=='hold_timeout'
    expiry=int(r['deny_ms'])+8000 if hold else start+30000
    require(t==expiry and int(r['stable_end'])==1,'expiry')
    with np.load(file) as z:
        o=z['observations']
        k=t//20
        require(not o[k:,17].any() and not z['requested'][k:].any() and not z['command'][k:].any(),'still commanding')
        last=int(o[k-1,8])
        stamp=last if hold and last>=0 else None
        step=z['plant'][k-1:,:2]
        drift=float(np.linalg.norm(step-step[0],axis=1).max()*1000)
        clear_ms=t-stamp if stamp is not None else None
        credit=None
        if hold:
            recent=[]
            for ev in reversed([event for event in events if event['ms']<t]):
                if not ev['current_clear'] or not ev['stop']:break
                recent.append(ev['ms'])
            require(recent and stamp is not None and min(recent)>=stamp,'clear evidence')
            credit=t-min(recent)
            require(credit<2000,'graph already had full clearance')
    return dict(site=r['site'],kind=r['kind'],arm=r['arm'],home_x=r['home_x'],reason=expected,
        graph=locked[0]['reason'],start=start,deny_ms=r['deny_ms'],at=t,last_clear_start=stamp,
        possible_clear_ms=clear_ms,graph_upper_ms=credit,short_ms=2000-credit if credit is not None else None,
        kept_ms=locked[-1]['ms']-t,reviews=len(locked),permit=0,request=0,cmd=0,drift_mm=drift,trace=r['trace'])

def verify(base,dest):
    tasks=read(base/'核验/任务.csv')
    rows=[review(base,r) for r in tasks if r['reason']!='complete']
    require(len(rows)==15 and sum(r['reason']=='hold_timeout' for r in rows)==13,'count')
    csv_out(dest,rows)
    print(len(rows),max(r['drift_mm'] for r in rows))
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
