"""Plan-level reporting. Admission depends on aggregate evidence, never on a future encounter."""
from pathlib import Path
import sys
from .audit import read,save,load,require,sha
from .study import OLD,planner,LAYOUT


def gate(rows,connected):
    if not connected:return 'NO_ROUTE'
    keys=planner.PAIRS+planner.EXTRA
    if (len(rows)!=len(keys) or len({r['site'] for r in rows})!=1 or
        any(r['branch']!='avoid' for r in rows) or {r['case'] for r in rows}!=set(keys)):return 'INCOMPLETE'
    ok={r['case'] for r in rows if r['usable'] in ('1',1)}
    if 'clear' not in ok:return 'EMPTY'
    if not {'plus','minus'}<=ok:return 'LANE'
    if not {'left','right'}<=ok:return 'UNMARKED'
    return 'OFFLINE_ONLY'


def stats(data):
    def total(key):return sum(int(r[key]) for r in data)
    def floor(key):return min((float(r[key]) for r in data if r[key]),default=None)
    return dict(runs=len(data),returned=total('strict'),signed=total('signed'),accepted=total('accepted'),
         usable=total('usable'),outside=total('outside'),overlap=sum(float(r['overlap_ms'])>0 for r in data),
         graph=sum(float(r['high_ms'])>0 for r in data),intersect=total('intersect'),occluded=len(data)-total('optical_consistency'),
         fails_stop=len(data)-total('all_still'),min_gap_mm=floor('gap_mm'),chord_m=floor('chord_m'),worst_overlap_ms=
         max((float(r['overlap_ms']) for r in data),default=None))


def evaluate(root,out):
    rows=read(out/'任务.csv')
    new=[r for r in rows if r['layout']=='new']
    missions=load(root/'巡检/设计.json')
    old=load(root/'旧图/设计.json')
    index={(r['site'],r['kind']):r for r in rows}
    require(len(rows)==len(index)==179 and len(new)==176,'all')
    table=[]
    for cfg,tag in [(missions,'new'),(old,'prior')]:
        for k in cfg['jobs']+cfg['rejected']:
            s,name=(k['site'],k['kind']) if isinstance(k,dict) else k[:2]
            r=index.get((s,name))
            require(bool(r)==(k in cfg['jobs']),'schedule')
            if r:require(sha(root/r['source'])==r['trace'] and r['first_ms']=='3000','frozen')
            table.append(dict(site=s,kind=name,layout=tag,started=int(bool(r)),device=0,trace=r['trace'] if r else None,
               accepted=int(r['accepted']) if r else 0,usable=int(r['usable']) if r else 0,
               reason=r['reason'] if r else cfg['closures'][s]['reason']))
    require(len(table)==280 and sum(r['started'] for r in table)==179,'denominator')
    save(out,'调度',table)
    pairs=[]
    routes=[]
    geo={r['site']:r for r in read(LAYOUT/'通道复核.csv')}
    for s in planner.SITES:
        allow=bool(missions['closures'][s]['legs'])
        trials=[r for r in new if r['site']==s and r['branch']=='avoid']
        decision=gate(trials,allow)
        def passed(k):return int(index.get((s,'avoid_'+k),{}).get('usable',0))
        routes.append(dict(site=s,passage=geo[s]['passage'],connected=int(allow),device=0,approved=int(decision=='OFFLINE_ONLY'),
           decision=decision,result='OFFLINE_ONLY' if decision=='OFFLINE_ONLY' else 'REVIEW',
           empty=passed('clear'),lane=passed('plus')+passed('minus'),extra=passed('right')+passed('left'),**stats(trials)))
        for k in planner.PAIRS:
            direct=index[s,'direct_'+k]
            control=index.get((s,'avoid_'+k))
            if control:
                require(missions['conditions']['direct_'+k][s]==missions['conditions']['avoid_'+k][s]
                   and all(direct[key]==control[key] for key in ('provider','expected_ms','scene_at_ms','world_valid','first_ms')),
                   'not paired')
            def delta(key):
                if control and direct[key] and control[key]:return float(control[key])-float(direct[key])
            pairs.append(dict(site=s,scenario=k,passage=geo[s]['passage'],paired=int(bool(control)),
                direct=direct['trace'],detour=control['trace'] if control else None,before=int(direct['usable']),
                after=int(control['usable']) if control else None,overlap_before=direct['overlap_ms'],
                overlap_after=control['overlap_ms'] if control else None,margin_change_mm=delta('gap_mm'),
                added_m=delta('length_m'),extra_ms=delta('end_ms') if control and control['strict']==direct['strict']=='1' else None))
    save(out,'路线',routes)
    save(out,'配对',pairs)
    past={(r['site'],r['kind']):r for r in read(OLD/'核验/任务.csv') if r['layout']=='new'}
    history=[]
    for r in table:
        if r['layout']!='prior':continue
        s,k=r['site'],r['kind']
        before=past.get((s,k))
        after=index.get((s,k))
        history.append(dict(site=s,kind=k,prior=before['trace'] if before else None,
             new=r['trace'],reason=r['reason'],old_overlap=before['overlap_ms'] if before else None,
             new_overlap=after['overlap_ms'] if after else None,prior_gap=before['gap_mm'] if before else None,
             new_gap=after['gap_mm'] if after else None,started=r['started'],usable=r['usable']))
    save(out,'旧图对照',history)
    groups=[]
    for tag in ('direct_available','direct_closed','avoid','prior'):
        if tag=='prior':data=[r for r in rows if r['layout']==tag]
        elif tag=='avoid':data=[r for r in new if r['branch']==tag]
        else:data=[r for r in new if r['branch']=='direct' and (tag=='direct_available')==
                          (geo[r['site']]['passage']!='closed')]
        for phase in ('empty','lane','unmarked'):
            part=[r for r in data if r['phase']==phase]
            if part:groups.append(dict(arm=tag,phase=phase,**stats(part)))
    require(sum(r['runs'] for r in groups)==len(rows),'aggregation')
    save(out,'分组',groups)
    for r in groups:print(*(r[k] for k in ('arm','phase','runs','returned','accepted','usable','overlap','min_gap_mm')))


if __name__=='__main__':evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
