"""Dual-session archived timing. Only positive decisions are delivered early."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv,json,sys
import numpy as np
from s2r_async.recorded import Original
from s2r_async.schedule import simulate_ready
from s2r_jointloop.camera_release import read_events,issues,aligned
from .alarm_sample import ROOT,read,require,digest,VISION
from .alarm_review import FILES,save
from .budget_core import tick,onsets,adjust,STEP,TTL,MS
D=VISION/'本台图像时序01'
HASH={D/'full.jsonl':'d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca',
      D/'gpu.jsonl':'c0f39ce2c84a1998c77399f79029a7b45800bc94deb60787012d62a985e0e616',
      D/'faults.csv':'6da46e05350d80c80c87c4692bd070e05ce071034c3368c3e85ab4ef7f2e2c36',
      D/'frames.jsonl':'78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6',
      ROOT/'clock/frames.jsonl':'591b1433a8777aa35f390d426023607637fc6424ce29d0624adb7ccfec70e5cf',
      ROOT/'clock/errors.jsonl':'1ce9a8270d59445a04cb769ceef7b96adc95c4b3b3f48eca7ee7ccd74500278a',
      ROOT/'replay/gpu.jsonl':FILES[ROOT/'replay/gpu.jsonl'],
      ROOT/'delivery/full.jsonl':FILES[ROOT/'delivery/full.jsonl']}
PROFILES={'native':None,'cap30':100,'goal':80}

def load(session):
    c=session=='C'
    f=ROOT/'clock' if c else D
    rows=read((ROOT/'delivery' if c else D)/'full.jsonl')
    raw=read((ROOT/'replay' if c else D)/'gpu.jsonl')
    frames=read(f/'frames.jsonl')
    faults=[(r['at_ns'],r['kind']) for r in read(f/'errors.jsonl')] if c else read_events(D)
    terminal=min((t for t,k in faults if k.endswith('_terminal')),default=10**30)
    rebuilt=aligned([dict(r,seq=i) for i,r in enumerate(raw)],frames,terminal)
    require(len(rows)==len(rebuilt)==(6400 if c else 5301),'coverage')
    for i,(r,p,g) in enumerate(zip(rows,rebuilt,raw,strict=True)):
        if c:p.update(region='C',source_seq=i+11099)
        require(r==p and g['seq']==r.get('source_seq',i),'unaligned release')
    return rows,frames,faults,terminal

def project(rows,frames,terminal,pc):
    out=[];timeline=[];prev=0
    for i,r in enumerate(rows):
        pair=frames[2*i:2*i+2]
        stamp=r['stamp_ns'];rx=r['received_ns'];ready=r['ready_ns'];early=r['early']
        received=rx if pc is None else stamp+30*MS
        if pc:
            ready,early=adjust(received,prev,rx,r['ready_ns'],r['early'],pc)
            require(ready==simulate_ready(received,prev,rx,r['ready_ns'],pc),'charge')
        gap=ready-prev if prev else 0
        bad=issues(ready-stamp,r['conversion_ns'],gap,r['skew_ns']+sum(x['uncertainty_ns'] for x in pair))
        for v in pair:bad.extend(v['invalid'])
        if ready>=terminal:bad.append('telemetry_ended')
        latest=max(y['host_ns'] for x in pair for y in x['refs'].values())
        require(latest<=rx,'recorded link from future')
        if latest>ready:bad.append('link_not_arrived')
        item=dict(r,received_ns=received,ready_ns=ready,age_ns=ready-stamp,gap_ns=gap,early=early,invalid=sorted(set(bad)))
        require(pc or item==r,'nominal mismatch')
        out.append(item)
        first=min((x[0] for x in early),default=ready)
        dq=max(v['dequeue_ns'] for v in pair)
        timeline.append(dict(seq=r.get('source_seq',i),stamp_ns=stamp,received_ns=received,first_positive_ns=first if early else None,
            ready_ns=ready,deadline_ns=stamp+TTL-r['conversion_ns'],skew_ns=r['skew_ns'],dequeue_max_ns=dq,latest_link_ns=latest,
            alarm=int(r['alarm']),people=int(r['people_risk']),strict=int(r['strict_links']),issues='|'.join(item['invalid']),
            before_board_dequeue=int(received-stamp<dq),before_link=int(ready<latest),advance_ns=ready-first))
        prev=ready
    return out,timeline

def causes(rows,key):
    return [int(r[key]) for r in rows]

def onset_events(rows,offsets):
    result=[]
    for key in ('alarm','people_risk'):
        for i in onsets(causes(rows,key)):
            row=rows[i]
            times=[at for at,human,cam in row['early'] if key=='alarm' or human]
            end=row['ready_ns'];first=min(times,default=end)
            shifts=[(tick(end,origin)-tick(first,origin))//STEP for origin in offsets]
            require(min(shifts)>=0,'negative advance')
            result.append(dict(category=key,seq=row.get('source_seq',i),seq_index=i,full_ns=end,early_ns=first if times else None,
                 lead_ms=(end-first)/MS,phases_earlier=sum(s>0 for s in shifts),minimum_ticks=min(shifts),maximum_ticks=max(shifts),
                 shifts='|'.join(map(str,shifts)),phase0=shifts[0],positive=int(bool(times)),
                 prior_three_negative=int(i>=3 and all(not r['alarm'] for r in rows[i-3:i])),
                 prior_three_strict=int(i>=3 and all(r['strict_links'] and not r['invalid'] for r in rows[i-3:i]))))
    return result

def phase(rows,faults,origin,idx):
    first=tick(rows[0]['ready_ns'],origin)
    end=max(rows[-1]['ready_ns'],max(t for t,k in faults))
    gates=[Original(rows,'early',faults),Original([dict(r,early=[]) for r in rows],'early',faults)]
    n=f=g=a=0
    permit=[0,0]
    first_issue=None;fault_tick=None;first_seq=None
    earlier=0;new_veto=0
    for at in range(first,end+STEP,STEP):
        early,full=[gate.tick(at) for gate in gates]
        require(early['full']==full['full'] and early['issues']==full['issues'] and not full['alerts'],'diverged')
        require(not early['admit'] or full['admit'],'early clearance')
        if first_issue is None and early['invalid']:
            first_issue=early['issues'][0];fault_tick=at;first_seq=rows[early['batch']].get('source_seq',early['batch'])
        permit[0]+=int(early['admit']);permit[1]+=int(full['admit'])
        new_veto+=int(early['block'] and not full['block'])
        earlier+=int(full['admit'] and not early['admit'])
        f+=len(early['full']);g+=len(early['telemetry']);a+=len(early['alerts']);n+=1
    delivered_flags=sum(len(r['early']) for r in rows)
    all_errors=len(faults)+sum(len(r['invalid'])for r in rows)
    require(f==len(rows) and a==delivered_flags and g==all_errors,'incomplete')
    bad=[r.get('source_seq',i) for i,(r,p) in enumerate(zip(rows,rows[1:]))
        if tick(p['ready_ns'],origin)>r['stamp_ns']+TTL-r['conversion_ns']]
    return dict(offset_ms=idx,first_tick_ns=first,n=n,pairs=f,early_messages=a,source_faults=len(faults),
        frame_faults=all_errors-len(faults),first_issue=first_issue,first_fault_ns=fault_tick,
        first_fault_after_ms=(fault_tick-first)/MS if first_issue else None,seq_at_fault=first_seq,permits_early=permit[0],
        permits_full=permit[1],permits_revoked=earlier,extra_alarm_indicator_ticks=new_veto,clock_breaks=len(bad),first_break_after=bad[0] if bad else None)

def run_case(job):
    sess,profile=job
    rows,frames,faults,terminal=load(sess)
    ref=rows[0]['ready_ns']
    rec,timeline=project(rows,frames,terminal,PROFILES[profile])
    origins=[ref+offset*MS for offset in range(20)]
    events=onset_events(rec,origins)
    phases=[phase(rec,faults,o,i) for i,o in enumerate(origins)]
    slack=[s['deadline_ns']-t['ready_ns'] for s,t in zip(timeline,timeline[1:])]
    stats=dict(pairs=len(rec),alarms=sum(causes(rec,'alarm')),strict=sum(causes(rec,'strict_links')),paired_alert=rec[0]['alarm'],
           no_clock_gap=sum(x>=0 for x in slack),full_tick_margin=sum(x>=STEP for x in slack),min_slack_ms=min(slack)/MS,
           min_breaks=min(r['clock_breaks']for r in phases),max_breaks=max(r['clock_breaks']for r in phases),
           projected_before_dequeue=sum(causes(timeline,'before_board_dequeue')),projected_before_links=sum(causes(timeline,'before_link')),
           p95_age_ms=float(np.percentile([r['age_ns']+r['conversion_ns'] for r in rec],95))/MS,
           permits_early=sum(causes(phases,'permits_early')),permits_full=sum(causes(phases,'permits_full')),
           extra_alarm_indicator_ticks=sum(causes(phases,'extra_alarm_indicator_ticks')),revoked=sum(causes(phases,'permits_revoked')),
           faults='|'.join(sorted({r['first_issue'] for r in phases})),
           first_ms_min=min(r['first_fault_after_ms'] for r in phases),first_ms_max=max(r['first_fault_after_ms']for r in phases))
    for k,p in [('alarm','alert'),('people_risk','risk')]:
        part=[r for r in events if r['category']==k]
        stats.update({p+'_onsets':len(part),p+'_hint':sum(r['positive']for r in part),
          p+'_all_phases':sum(r['minimum_ticks']>0 for r in part),p+'_earlier':sum(r['phases_earlier']for r in part)})
    print(sess,profile,stats,flush=True)
    return [[dict(session=sess,profile=profile,**r) for r in v] for v in ([stats],phases,events,timeline)]

def main(dest):
    for p,h in HASH.items():require(digest(p)==h,'input fingerprint')
    with ProcessPoolExecutor(4) as pool:out=list(pool.map(run_case,[(s,p)for s in 'CD'for p in PROFILES]))
    dest.mkdir()
    for i,name in enumerate(('时效汇总','相位','告警边沿','交付时间')):
        save(dest/(name+'.csv'),[r for job in out for r in job[i]])
    with (dest/'来源.json').open('x') as f:json.dump({str(p):h for p,h in HASH.items()},f,ensure_ascii=False,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
