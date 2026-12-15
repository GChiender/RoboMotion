"""Replay decisions using only past completions. Distinguish wall time from cost replay."""
from collections import Counter
from pathlib import Path
import csv
import json
import sys
import numpy as np
from s2r_recheck.rgb_live import REF
from s2r_recheck.rgb_clocks import LIMITS
from .fresh import MS, ARMS, PAUSES, RESERVE, VISION, f, clocks, deadline, next_open, choose
from .fresh import sha, jsonl, write, require
from . import fresh
from .fresh_gate import Gate, challenge

PREVIOUS = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_sweep/eyes/正式/实速/async.jsonl'
PREV_HASH = 'f061b7f5c68be364e5b3803c70fc67dab761012a1b8065cca8d6cf5e1a259fc9'


def table(path,rows):
    with path.open('x',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(data,percentile=50):
    v=list(data)
    return round(float(np.percentile(v,percentile)),3) if v else None


def ok(pair):
    if len(pair)!=2 or tuple(v['camera'] for v in pair)!=f.CAMS:return False
    a,b=pair
    if a['sequence']!=b['sequence'] or a['boot']!=b['boot'] or a['batch']!=b['batch']:return False
    if abs(a['board_ns']-b['board_ns'])>10*MS:return False
    for v in pair:
        if (not v['origin_matches'] or not 0<=v['clock_uncertainty_ns']<=MS
            or v['raw_estimate_ns']!=v['estimate_ns']
            or not 0<v['dequeue_ns']<=v['host_ns']-v['raw_estimate_ns']):return False
        for name,limit in LIMITS.items():
            r=v['refs'].get(name)
            if not r or r.get('status')!='ok':return False
            if not (r['host_ns']<=v['host_ns'] and 0<=r['age_ns']==v['board_ns']-r['stamp_ns']<=limit
                    and 0<(r['previous_host_gap_ns'] or 0)<=20*MS
                    and 0<(r['previous_board_gap_ns'] or 0)<=limit):return False
    return True


def audit(rows,anchors,policy,mode):
    """Check every chosen id by reconstructing the ready prefix without calling choose()."""
    require(len(rows)==len(anchors)==576,'scope')
    origin=min(rows[0]['rx'])
    last=previous=-1
    for i,(r,pair) in enumerate(zip(rows,anchors,strict=True)):
        require(i==r['batch'] and r['sequence']==4473+i and r['expiry']==deadline(pair)
                and r['rx']==[v['host_ns'] for v in pair] and r['digest']==[v['sha256'] for v in pair]
                and all(v['sequence']==r['sequence'] and v['batch']==i for v in pair),'identity')
        require(last<=r['complete']<=r['dispatch'] and all(a<=b<=c<d<=r['complete']
                for a,b,c,d in zip(r['rx'],r['put'],r['start'],r['end'],strict=True)),'future')
        t=r['dispatch']
        require(t>=previous and (mode!='pause' or all(not p*MS<=t-origin<(p+500)*MS for p in PAUSES)),
                'busy or paused')
        action='infer'
        if policy=='latest':
            if i+1<len(rows) and rows[i+1]['complete']<=t:action='replaced'
            elif t>r['expiry']:action='expired'
            elif r['expiry']-t<RESERVE:action='budget'
        require(r['action']==action,'wrong decision')
        last=r['complete']
        if action!='infer':
            require('done' not in r and 'full' not in r,'fabricated inference')
            previous=t
        else:
            require(t<=r['infer']<r['done'] and r['reset']==(i>0 and rows[i-1]['action']!='infer')
                    and len(r['full'])==2,'invalid run')
            previous=r['done']


def simulate(base,policy,mode):
    """Paired sensitivity only. Reuse fixed services, never assign recognition to skipped frames."""
    items=[(r['batch'],r['complete'],r['expiry']) for r in base]
    require(len(items)>0 and all(a[1]<=b[1] for a,b in zip(items,items[1:])), 'completion order')
    cursor=0
    previous=-1
    tick=0
    out=[]
    origin=min(base[0]['rx'])
    while cursor<len(items):
        tick=next_open(max(tick,items[cursor][1]),origin,mode)
        k,skip=choose(policy,items[cursor:],tick)
        for i,action in skip:
            b=base[i]
            out.append(dict(batch=i,sequence=b['sequence'],dispatch=tick,action=action,expiry=b['expiry']))
            cursor+=1
        if k is None:continue
        b=base[k]
        cost=b['done']-b['dispatch']
        require(k==cursor and cost>0,'service')
        out.append(dict(batch=k,sequence=b['sequence'],expiry=b['expiry'],dispatch=tick,action='infer',done=tick+cost,
                        infer=tick,reset=previous+1!=k))
        previous=k
        cursor+=1
        tick+=cost
    return out


def historical(anchors):
    require(sha(PREVIOUS)==PREV_HASH,'prior experiment')
    rows=[]
    for i,(r,pair) in enumerate(zip(jsonl(PREVIOUS),anchors,strict=True)):
        shift=r['origin']-r['base']
        require(i==r['batch'] and [v['sha256'] for v in r['views']]==[v['sha256'] for v in pair]
            and [t+shift for t in r['due']]==[v['host_ns'] for v in pair],'archive identity')
        rows.append(dict(batch=i,sequence=i+4473,complete=max(r['end'])+shift,
                         rx=[v['host_ns'] for v in pair],expiry=deadline(pair),
                         dispatch=r['infer']+shift,done=r['done']+shift))
    return rows


def events(tag,rows,anchors,refs,measured):
    g=Gate()
    items=[]
    for i,(r,pair) in enumerate(zip(rows,anchors,strict=True)):
        base=refs[2*i:2*i+2]
        alarm=any(v['alarm'] for v in base)
        person=any(v['near'] or v['uncertain'] for v in base)
        source=min(s['raw_estimate_ns'] for s in pair)
        rec=dict(test=tag,sequence=r['sequence'],action=r['action'],dispatch=r['dispatch'],source=source,
                 expires=r['expiry'],links=int(ok(pair)),ref_alarm=int(alarm),ref_person=int(person),
                 done=None,age_ms=None,queue_ms=None,service_ms=None,reset=None,eligible=0,reason=r['action'],
                 alarm=None,person=None,changed_sides=None,lost_alarm=None,lost_person=None,added_alarm=None)
        if 'done' not in r:
            g.drop(r['dispatch'])
        else:
            t=r['done']
            active=False
            if measured:
                views=r['full']
                changed=sum(v!={k:b[k] for k in v} for v,b in zip(views,base,strict=True))
                if tag.startswith('fifo'):require(not changed,'FIFO drift')
                active=any(v['alarm'] for v in views)
                risk=any(v['near'] or v['uncertain'] for v in views)
                rec.update(alarm=int(active),person=int(risk),changed_sides=changed,
                           lost_alarm=int(alarm and not active),lost_person=int(person and not risk),
                           added_alarm=int(active and not alarm),queue_ms=(r['dispatch']-r['complete'])/MS)
            why=[]
            if t>r['expiry']:why.append('age')
            if g.last>=0 and t-g.last>250*MS:why.append('gap')
            if not rec['links']:why.append('links')
            if r['reset']:why.append('sequence')
            accepted=g.observe(t,i,source,r['expiry'],bool(rec['links']),active)
            require(accepted==bool(not why),'gate implementation')
            rec.update(done=t,age_ms=250+(t-r['expiry'])/MS,service_ms=(t-r['infer'])/MS,reset=int(r['reset']),
                       eligible=int(accepted),reason='|'.join(why) or 'ok')
        items.append(rec)
    return items


def rolling(values):
    edges=np.diff(np.r_[0,np.asarray(values,int),0])
    return int(max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),default=0))


def replay(items,start,end,measured):
    """Run the gate at 20 one-millisecond phases. A drop invalidates older evidence immediately."""
    times=np.arange(start,end,MS,dtype=np.int64)
    emit=np.asarray([q['done'] or q['dispatch'] for q in items],dtype=np.int64)
    exp=np.asarray([q['expires'] for q in items],dtype=np.int64)
    good=np.asarray([q['eligible'] for q in items],dtype=bool)
    require(np.all(np.diff(emit)>=0),'event order')
    idx=np.searchsorted(emit,times,side='right')-1
    live=(idx>=0)&good[idx]&(times<=exp[idx])
    metrics=dict(ticks=len(times),fresh=int(live.sum()),pct=round(100*float(live.mean()),3),
                 longest=max(rolling(live[i::20]) for i in range(20)),continuous=sum(
                     int(live[i::20].all()) for i in range(20)))
    mask=np.zeros(len(times),dtype=np.uint8)
    mask[live]=1
    if measured:
        for phase in range(20):
            gate=Gate()
            optimistic=Gate()
            k=0
            for j in range(phase,len(times),20):
                t=int(times[j])
                while k<len(items) and int(emit[k])<=t:
                    q=items[k]
                    for a in (gate,optimistic):
                        if q['done'] is None:a.drop(q['dispatch'])
                        else:a.observe(q['done'],k,q['source'],q['expires'],bool(q['links']),bool(q['alarm']))
                    k+=1
                fresh_ok,permit=gate.sample(t)
                _,best=optimistic.sample(t,True)
                require(fresh_ok==live[j] and not permit,'evidence or clearance')
                if fresh_ok and not gate.alarm:mask[j]|=2
                if best:mask[j]|=4
        metrics.update(no_alarm_ticks=int(((mask&2)>0).sum()),with_external_clear=int(((mask&4)>0).sum()),
                       no_evidence_permits=0)
    return metrics,mask


def aggregate(name,items,metrics,measured):
    selected=[q for q in items if q['done'] is not None]
    stale=[q for q in selected if q['done']>q['expires']]
    dropped=[q for q in items if q['done'] is None]
    count=Counter(q['action'] for q in items)
    report=dict(test=name,measured=int(measured),inferred=len(selected),dropped=len(dropped),expired=len(stale),
                replaced=count['replaced'],too_old=count['expired'],reserve=count['budget'],
                resets=sum(q['reset'] for q in selected),eligible=sum(q['eligible'] for q in selected),
                median_ms=pct(q['age_ms'] for q in selected),p95_ms=pct((q['age_ms'] for q in selected),95),
                service_ms=pct(q['service_ms'] for q in selected),
                queue_ms=pct(q['queue_ms'] for q in selected) if measured else None,
                skipped_ref_alarm=sum(q['ref_alarm'] for q in dropped),
                skipped_ref_person=sum(q['ref_person'] for q in dropped))
    for k in ('alarm','person','lost_alarm','lost_person','added_alarm','changed_sides'):
        report[k]=sum(q[k] for q in selected) if measured else None
    report['timely_ref_alarm']=sum(q['ref_alarm'] and q['alarm'] and q['eligible'] for q in selected) if measured else None
    report['timely_ref_person']=sum(q['ref_person'] and q['person'] and q['eligible'] for q in selected) if measured else None
    report.update(metrics)
    return report


def interruptions(tag,items,origin,end):
    """Separate link-loss injection over already measured decisions; no simulated V10 outputs."""
    rows=[]
    for p in PAUSES:
        start=origin+p*MS
        up=start+500*MS
        limit=min([origin+x*MS for x in PAUSES if x>p]+[end])
        for failure in (False,True):
            g=Gate()
            events=[(q['done'] or q['dispatch'],2,i,q) for i,q in enumerate(items)]
            if failure:events.extend([(start,0,-1,None),(up,1,-1,None)])
            for t in range(start,limit,20*MS):events.append((t,3,-1,None))
            streak=denied=0
            first=third=None
            old=old_active=nonzero=0
            for t,kind,i,q in sorted(events):
                if t>=limit:break
                if kind==0:g.lose(t);continue
                if kind==1:g.up(t);continue
                if kind==3:
                    fresh_ok,permit=g.sample(t)
                    if t<up and failure:
                        require(not fresh_ok,'old data through disconnect')
                        denied+=1
                    nonzero+=int(permit)
                    continue
                if q['done'] is None:
                    g.drop(t)
                    streak=0
                    continue
                accepted=g.observe(t,i,q['source'],q['expires'],bool(q['links']),bool(q['alarm']))
                if not failure:require(accepted==bool(q['eligible']),'observation divergence')
                if t>=up and q['source']<up:
                    old+=1
                    old_active+=int(accepted)
                    if failure:require(not accepted,'pre-reconnect source')
                if t>=up and q['source']>=up and accepted:
                    streak+=1
                    if first is None:first=t
                    if third is None and streak==3:third=t
                else:streak=0
            require(not nonzero and (not failure or denied==25),'fault permit')
            elapsed=lambda t:None if t is None else round((t-up)/MS,3)
            rows.append(dict(test=tag,begin_ms=p,silent_or_link='link' if failure else 'silent',
                             until_ms=round((limit-up)/MS,3),first_ms=elapsed(first),third_ms=elapsed(third),
                             old_arrivals=old,accepted_old=old_active,blocked_ticks=denied,permits=nonzero))
    return rows


def corruptions(anchors):
    """Negative controls on archived metadata. Repeat for every otherwise eligible pair."""
    from copy import deepcopy
    rows=[]
    for pair in anchors:
        if not ok(pair):continue
        for j in (0,1):
            p=list(deepcopy(pair))
            bad=p[j]
            def exercise(case):
                g=Gate()
                for n in range(0,2201,100):
                    g.observe(n*MS,n//100,n*MS,n*MS+250*MS,True,False)
                    for x in range(n,n+100,20):state=g.sample(x*MS,True)
                require(state==(True,True),'positive control')
                quality=ok(p)
                accepted=g.observe(2300*MS,23,2300*MS,2550*MS,quality,False)
                fresh_ok,permit=g.sample(2300*MS,True)
                require(not quality and not accepted and not permit and not fresh_ok,'damaged reference accepted')
                rows.append(dict(sequence=pair[j]['sequence'],camera=pair[j]['camera'],fault=case,pre=1,eligible=0,permit=0))
            for name,limit in LIMITS.items():
                q=bad['refs'][name]
                for fault,key,val in [('future','host_ns',bad['host_ns']+1),
                                       ('gap','previous_host_gap_ns',20*MS+1),
                                       ('age','age_ns',limit+1)]:
                    copy=q.copy()
                    q[key]=val
                    if key=='age_ns':q['stamp_ns']=bad['board_ns']-val
                    exercise(name+'_'+fault)
                    q.update(copy)
            for field,val in [('boot',bad['boot']+1),('sequence',bad['sequence']-1),
                              ('raw_estimate_ns',bad['host_ns']+1),('clock_uncertainty_ns',MS+1),
                              ('board_ns',p[1-j]['board_ns']+10*MS+1)]:
                old=bad[field];bad[field]=val
                exercise(field)
                bad[field]=old
            del p[j]
            exercise('missing')
    return rows


def run(src,out):
    from .fresh_report import render
    out.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((src/'index.json').read_bytes())
    require(manifest['code']==sha(Path(fresh.__file__)) and manifest['V10']==f.LOCK
            and manifest['reserve_ns']==RESERVE and manifest['pauses']==list(PAUSES),'strategy')
    for file,digest in manifest['source'].items():
        require(sha(f.SOURCE/file)==digest,'footage identity')
    ref=VISION/'实录巡检01/本场检测/frames.jsonl'
    require(sha(ref)==REF,'reference')
    refs=jsonl(ref)
    anchors=clocks()
    require(len(refs)==1152 and all(v['sha256']==r['sha256'] and v['sequence']==r['sequence']
            for v,r in zip((v for p in anchors for v in p),refs,strict=True)),'reference mismatch')
    start=min(v['host_ns'] for v in anchors[0])
    end=max(v['host_ns'] for v in anchors[-1])+250*MS
    panels={}
    raw={}
    for name in ARMS:
        rows=jsonl(src/(name+'.jsonl'))
        audit(rows,anchors,*name.split('_'))
        raw[name]=rows
        panels[name]=events(name,rows,anchors,refs,True)
    for group,base in [('clean',raw['fifo_clean']),('pause',raw['fifo_pause']),('busy',historical(anchors))]:
        for policy in ('fifo','latest'):
            tag='cost_'+policy+'_'+group
            estimated=simulate(base,policy,group)
            panels[tag]=events(tag,estimated,anchors,refs,False)
    checks=challenge()
    adverse=corruptions(anchors)
    table(out/'时标反例.csv',adverse)
    totals={}
    recovery=[]
    masks={}
    for tag,records in panels.items():
        real=tag in ARMS
        metrics,masks[tag]=replay(records,start,end,real)
        totals[tag]=aggregate(tag,records,metrics,real)
        if real:recovery.extend(interruptions(tag,records,start,end))
    table(out/'逐对.csv',[r for items in panels.values() for r in items])
    table(out/'汇总.csv',list(totals.values()))
    table(out/'恢复.csv',recovery)
    table(out/'故障.csv',checks)
    np.savez_compressed(out/'每毫秒.npz',origin_ns=np.int64(start),**masks)
    faults={}
    for case in dict.fromkeys(x['case'] for x in checks):
        group=[x for x in checks if x['case']==case]
        faults[case]={field:[min(r[field] for r in group),max(r[field] for r in group)]
                      for field in ['first_deny_ms','evidence_ms','requalified_ms']}
    result=dict(tests=totals,origin=start,horizon=end,phase_ms=list(range(20)),faults=faults,
                cases=len(checks),negative_controls=len(adverse),unsafe=sum(r['unsafe'] for r in checks),calls=len(recovery),
                ref_alarm=sum(q['ref_alarm'] for q in panels['fifo_clean']),
                ref_person=sum(q['ref_person'] for q in panels['fifo_clean']),
                links=[q['sequence'] for q in panels['fifo_clean'] if not q['links']],
                ref=REF,archive=PREV_HASH,sources={p.name:sha(p) for p in sorted(src.glob('*.json*'))})
    write(out/'核验.json',result)
    with (out/'时效与恢复.md').open('x') as fp:fp.write(render(result,recovery))
    for key,b in totals.items():print(key,b['eligible'],b['pct'],b['skipped_ref_alarm'],b['lost_alarm'],b['lost_person'])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
