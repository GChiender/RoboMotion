"""Score frozen outputs only after all live and simulated decisions for the run are complete."""
from pathlib import Path
from itertools import groupby
import json,sys
import numpy as np
from s2r_coast.fresh_audit import table,REF
from s2r_rgb.inputs import write
from . import vision_gpu
from .vision_loop import graph,probe,FAULTS
from .vision import (PREV,PREV_SHA,FAULT_SHA,AlarmBook,STEP,TTL,MS,old,require,jsonl,
                     sha,audit,ceiling,period_windows,faults,evidence,tick_rows,coverage,pct)


def retain(data,signals):
    """Snapshot directly before dispatch, ignoring any later arriving positive."""
    b=AlarmBook()
    j=0
    for r in data:
        t=r['dispatch_ns']
        while j<len(signals) and signals[j][0]<=t and signals[j][1]<r['sequence']:
            when,seq,expires,a,p,*_=signals[j]
            b.publish(when,expires,a,p)
            j+=1
        held,person,recent=b.status(t)
        r.update(held_before=int(held),person_before=int(person),recent_before=int(recent))


def scores(name,data,raw,refs):
    measured=[q for q in data if q['done_ns'] is not None]
    for i,q in enumerate(data):
        pair=refs[i*2:i*2+2]
        require([v['sequence'] for v in pair]==[q['sequence']]*2,'reference id')
        q['test']=name
        q['ref_alarm']=int(any(v['alarm'] for v in pair))
        q['ref_person']=int(any(v['near'] or v['uncertain'] for v in pair))
        if q['done_ns'] is not None and 'fifo' in name:
            require(all(v=={k:r[k] for k in v} for v,r in zip(raw[i]['full'],pair,strict=True)),'drift')
    dropped=[q for q in data if q['done_ns'] is None]
    missed=[q for q in dropped if q['ref_alarm']]
    pairs=[q for q in data if q['ref_alarm']]
    before=[(r['done_ns']-r['first_warning_ns'])/MS for r in measured
            if r['first_warning_ns'] is not None and r['full_warning']]
    direct=sum(bool(r['direct_warning']) for r in pairs)
    original=sum(bool(r['timely'] and r['full_warning']) for r in pairs)
    require(direct>=original,'lost full warning')
    out=dict(pairs=len(data),run=len(measured),skipped=len(dropped),
             dropped_alarm=len(missed),dropped_person=sum(q['ref_person'] for q in dropped),
             already_held=sum(q['held_before'] for q in missed),prior_unexpired=sum(q['recent_before'] for q in missed),
             ref_alarm=len(pairs),ref_person=sum(q['ref_person'] for q in data),
             timely_full=original,timely_any=direct,extra=direct-original,
             ontime_links=sum(bool(q['direct_warning'] and q['eligible']) for q in pairs),
             full_eligible=sum(q['eligible'] for q in measured),lead_median_ms=pct(before),
             lead_p95_ms=pct(before,95),changed_full_alarm=sum(q['full_warning']!=q['ref_alarm'] for q in measured),
             tap_without_full=sum(q['tapped'] and not q['full_warning'] for q in measured),
             positive_stale=sum(q['first_warning_ns'] is not None and q['first_warning_ns']>q['expiry_ns'] for q in measured),
             early_person=sum(q['first_person_ns'] is not None and q['first_person_ns']<=q['expiry_ns']
                              and q['ref_person'] for q in measured),
             full_person=sum(bool(q['full_person'] and q['timely'] and q['ref_person']) for q in measured))
    groups=[]
    for what,key in [('alarm','first_warning_ns'),('person','first_person_ns')]:
        for positive,idx in groupby(data,key=lambda r:r['ref_'+what]):
            if not positive:continue
            g=list(idx)
            wins=[r for r in g if r[key] is not None and r[key]<=r['expiry_ns']]
            first=min((r[key] for r in wins),default=None)
            groups.append(dict(test=name,type=what,start=g[0]['sequence'],end=g[-1]['sequence'],length=len(g),
                        previously_held=g[0]['held_before' if what=='alarm' else 'person_before'],
                        onset_in_time=int(g[0] in wins),any_in_time=int(bool(wins)),
                        first_latency_ms=None if first is None else (first-g[0]['source_ns'])/MS,
                        skipped=sum(q['done_ns'] is None for q in g)))
        part=[g for g in groups if g['type']==what]
        out[what+'_episodes']=len(part)
        out[what+'_onsets']=sum(g['onset_in_time'] for g in part)
        out[what+'_episodes_hit']=sum(g['any_in_time'] for g in part)
    return out,groups


def returns(test,records,start,end):
    """No restoration of authorization. Count only evidence captured after a stall."""
    out=[]
    for at in old.PAUSES:
        resume=start+(at+500)*MS
        stop=min([start+x*MS for x in old.PAUSES if x>at]+[end])
        first=triple=warning=None
        streak=0
        for r in records:
            if r['source_ns']<resume:continue
            if r['first_warning_ns'] is not None and r['first_warning_ns']<stop and r['direct_warning'] and warning is None:
                warning=r['first_warning_ns']
            if r['eligible'] and r['done_ns']<stop:
                streak+=1
                if first is None:first=r['done_ns']
                if streak==3 and triple is None:triple=r['done_ns']
            else:streak=0
        elapsed=lambda x:None if x is None else round((x-resume)/MS,3)
        out.append(dict(test=test,pause_ms=at,window_ms=elapsed(stop),first_ms=elapsed(first),
                        third_ms=elapsed(triple),warning_ms=elapsed(warning)))
    return out


def fixed(anchors):
    rx=[];exp=[]
    for j,p in enumerate(anchors):
        shift=j*100*MS-min(v['raw_estimate_ns'] for v in p)
        rx.append(max(v['host_ns'] for v in p)+shift)
        exp.append(old.deadline(p)+shift)
    return period_windows(rx,exp)


def run(src,out):
    from .vision_report import render
    old.require(sha(PREV/'SHA256SUMS')==PREV_SHA,'prior manifest')
    pins={k:h for h,k in (l.split('  ',1) for l in (PREV/'SHA256SUMS').read_text().splitlines())}
    meta=json.loads((src/'instrument.json').read_bytes())
    index=json.loads((src/'index.json').read_bytes())
    require(meta['script']==sha(Path(vision_gpu.__file__)) and meta['base']==index['code']==sha(Path(old.__file__))
            and index['V10']==old.f.LOCK and index['reserve_ns']==old.RESERVE,'frozen model or code')
    for relative,digest in index['source'].items():require(sha(old.f.SOURCE/relative)==digest,'raw hash')
    out.mkdir(exist_ok=True,parents=True)
    anchors=old.clocks()
    start=min(v['host_ns'] for v in anchors[0])
    end=max(v['host_ns'] for v in anchors[-1])+TTL
    failures=faults(start,end)
    panels={}
    masks={}
    transitions=[]
    recovery=[]
    ticks=[]
    sources={}
    for repeat in ['prior','tap']:
        for a in old.ARMS:
            name=repeat+'_'+a
            path=(src if repeat=='tap' else PREV/'正式/耗时')/(a+'.jsonl')
            if repeat=='prior':
                require(sha(path)==pins[path.relative_to(PREV.parents[2]).as_posix()],'prior results')
            raw=jsonl(path)
            notes=jsonl(src/(a+'_tap.jsonl')) if repeat=='tap' else []
            sources[name]=sha(path)
            audit(raw,anchors,*a.split('_'))
            full,sig,drops,records=evidence(raw,notes,anchors)
            timeline=tick_rows(full,sig,drops,failures,start,
                               max(end,sig[-1][0]+STEP,drops[-1][0]+STEP if drops else 0))
            retain(records,sig)
            transitions.extend(graph(name,timeline))
            measures,masks[name]=coverage(records,start,end,failures)
            ticks.extend(dict(test=name,**r) for r in timeline)
            step_data=masks[name][::20]
            require(all(bool(x&4)==(not r['flags']) for x,r in zip(step_data,timeline)), 'phase check')
            if a.endswith('_pause'):recovery.extend(returns(name,records,start,end))
            panels[name]=(records,raw,measures)
    controls=[probe(case,p) for case in FAULTS for p in range(20)]
    # No reference labels above this boundary. Reference output is used only to count losses.
    target=old.VISION/'实录巡检01/本场检测/frames.jsonl'
    require(sha(target)==REF,'reference')
    refs=jsonl(target)
    require([u['sha256'] for u in refs]==[v['sha256'] for p in anchors for v in p],'reference frames')
    summaries=[]
    episodes=[]
    pairs=[]
    for name,(records,raw,measures) in panels.items():
        counts,groups=scores(name,records,raw,refs)
        summaries.append(dict(test=name,**counts,**measures))
        pairs.extend(records)
        episodes.extend(groups)
        print(name,counts['full_eligible'],counts['timely_full'],counts['timely_any'],measures['new_pct'])
    for title,rows in [('恢复',recovery),('逐拍',ticks),('逐对',pairs),('分段',episodes),('任务图',transitions),('故障',controls),('汇总',summaries)]:
        table(out/(title+'.csv'),rows)
    np.savez_compressed(out/'相位.npz',start_ns=np.int64(start),**masks)
    missed=[q for q in episodes if q['test']=='tap_latest_pause' and not q['onset_in_time']]
    results=dict(summary=summaries,missed=missed,recovery=recovery,measure_ns=end-start,ceiling=ceiling(anchors),fixed_10hz=fixed(anchors),
        reference=REF,history=PREV_SHA,source=sources,inputs={p.name:sha(p) for p in sorted(src.iterdir())},
        faults=failures,fault_file=FAULT_SHA,positive=len(controls),retries=sum(q['clean_retries'] for q in controls),
        first_stops=sorted(set(q['first_stop'] for q in controls)),permits=sum(t['permit'] for t in transitions),
        calls=len(transitions),challenges=sum(c['permit_after_fault'] for c in controls))
    write(out/'核验.json',results)
    with (out/'双摄报警.md').open('x') as stream:stream.write(render(results))


if __name__=='__main__':
    import os
    os.environ['LANGSMITH_TRACING']=os.environ['LANGCHAIN_TRACING_V2']='false'
    def offline(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):raise RuntimeError('local replay only')
    sys.addaudithook(offline)
    run(*map(Path,sys.argv[1:]))
