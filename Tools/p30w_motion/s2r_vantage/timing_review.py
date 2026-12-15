"""Compare delivered observations against clean-route controls, without any policy imports."""
from collections import defaultdict
from pathlib import Path
import csv,json,sys
import numpy as np
from s2r_detour import lead_chain as ch
from s2r_detour.lead_review import table
from math import ceil
from .timing_check import (need,packets,schedule,authority,positions,overlap,time,starts,
                           confirmed,change,earliest,difference)

MANIFEST='320a26cb7ec4b7c123bc601cbe5fe5c3c9616f3983119f559eef5751be5b5048'
N=700
T=np.arange(N)*20
SITES=['N41'+str(i) for i in [1,2,3,4,5,6,8]]
CASES=['avoid_clear']+[b+'_'+s for b in ('avoid','around') for s in ('matched','later6','later12')]


def read(root):
    need(ch.digest(root/'SHA256SUMS')==MANIFEST,'wrong seal')
    hashes={k:h for h,k in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
    for k in ('复验/设计.json','核验/时序.csv','核验/任务.csv'):
        need(ch.digest(root/k)==hashes[k],k)
    rows={}
    ticks=defaultdict(list)
    for name in ('任务','时序'):
        with (root/'核验'/(name+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['branch'] not in ('avoid','around'):continue
                key=r['site'],r['kind']
                if name=='任务':
                    need(key not in rows and r['horizon_ms']=='14000','job')
                    rows[key]=r
                else:
                    ticks[key].append(r)
    need(set(ticks)==set(rows)=={(s,k) for s in SITES for k in CASES},'denominator')
    cfg=ch.record(root/'复验/设计.json')
    need(cfg['closures']['N417']['status']=='REVIEW' and len(cfg['rejected'])==7,'rejections')
    return rows,ticks,cfg,hashes


def controls(root,r,hashes):
    # Loader checks RGB, NPZ, motion, pose, exposure clock, sensor queue and hold receipts.
    site,k=r['site'],r['kind']
    p=root/r['source']
    for file in (p.with_name('review.json'),p.parent.parent/'result.json',
                 root/'复验'/k/'lookout'/(site+'-run.json')):
        need(hashes[str(file.relative_to(root))]==ch.digest(file),'review provenance')
    log=ch.record(p.with_name('review.json'))
    q,ob,req,cmd,raw,cap,rgb,clock,cues,xy,spin,_=ch.load(root,dict(r,branch='复验'))
    with np.load(p) as z:mit=z['mit'][:N]
    need(mit.shape==(N,16,6) and np.isfinite(mit).all(),'actuators')
    high=authority(log['events'],T)
    enabled=ob[:,17].astype(bool)
    need(time(high)==200 and time(enabled)==time(req.any(1))==3000 and not (enabled&~high).any(),'launch')
    # Actual graph transitions also include controller-edge denials between periodic dispatches.
    values=dict(ob=ob,req=req,cmd=cmd,mit=mit,high=high[:,None],q=q)
    return values,raw,cap,rgb,clock,cues,xy,spin,log


def compare(rows,expected):
    for k,v in expected.items():
        actual=[float(x[k]) for x in rows]
        need(np.allclose(actual,v,rtol=0,atol=1e-8),'wrong tick field '+k)


def check(row,expected):
    for key,v in expected.items():
        a=row[key]
        need((a=='' if v is None else bool(a) and abs(float(a)-v)<1e-6),'wrong task field '+str((key,v,a)))


def tool_time(flag):
    # t=0,80,... deliver 60 ms later. t=40,120,... deliver 20 ms later.
    sampled=time(flag[::80],40)
    delivered=None if sampled is None else sampled+(20 if sampled%80 else 60)
    return sampled,delivered


def diagnose(root,row,ticks,c,hashes,baseline):
    values,raw,cap,rgb,clock,cues,xy,spin,log=controls(root,row,hashes)
    q,o,req,cmd,high=(values[k] for k in ['q','ob','req','cmd','high'])
    graph=high[:,0]
    enabled=o[:,17].astype(bool)
    k=row['kind']
    wide=row['branch']=='around'
    live,zone,fine,sector,gap,f,y,world=positions(q,c,wide)
    onset=time(live,.5)
    vis=ch.visual(rgb,clock,cap,cues,o,onset)
    ch.projection(q,*world,rgb)
    ch.eq(raw[6:,0],T,'raw clock')
    ch.eq(raw[6:,2],~sector[:-1:40],'projected range')
    for back,stored in zip(schedule(raw[:,0],raw[:,2]),raw[:,[1,3,4]].T,strict=True):
        ch.eq(back,stored,'queue')
    ch.eq(packets(raw[:,0],raw[:,2]),raw[:,5],'range approval')
    ch.eq(raw[6:,5],o[:,10],'consumed')
    # Reconstruct known coverage and compare per tick, including delivered permissions.
    upper=overlap(zone[:-1],graph)
    lower=overlap(zone[:-1],enabled)
    strict=overlap(fine[:-1],enabled)
    compare(ticks,dict(t=T,inside_ms=zone[:-1].reshape(-1,40).sum(1)*.5,enabled=enabled,
            graph=graph,graph_overlap_ms=upper,overlap_ms=lower,range_raw=sector[:-1:40],
            range_received=1-o[:,10],early_alarm=o[:,12],rgb=o[:,11],peak=xy,spin=spin,
            blocked=o[:,7],cmd=np.linalg.norm(cmd,axis=1)))
    audit=dict(site=row['site'],branch=row['branch'],kind=k,trace=row['trace'],
               baseline_trace=baseline[0] if baseline else row['trace'],target=int(c['target']))
    sampled,arrival=tool_time(sector)
    need(arrival==time(o[:,10]==0),'range onset')
    first_alarm=earliest([arrival,vis['cue_tick_ms'],vis['pair_tick_ms']])
    deny=time(o[:,7])
    need(deny==first_alarm,'denial')
    if deny is not None:
        i=deny//20
        need(enabled[i-1] and not enabled[i] and graph[i-1] and not graph[i],'decision')
        all_stops=[x for x in log['events'] if x['ms']==deny]
        need(len(all_stops)==1 and 'STOP' in all_stops[0]['effects'],'graph')
        resume=log['restarts'][0][1]//20
        valid=(xy<=.01)&(spin<=.05)
        zero=20*(i+ch.first(~cmd[i:resume].any(1)))
        stable=ch.confirm(valid[:resume],i)
        need(not cmd[zero//20:resume].any() and not req[i:resume].any() and not enabled[i:resume].any(),'stopped')
    else:
        need(not c['target'] and not log['restarts'],'empty')
        zero=stable=None
    ok=(xy<=.01)&(spin<=.05)&~enabled&~cmd.any(1)
    ix=ch.first(zone)
    entry=time(zone,.5)
    dwell=confirmed(entry,ok)
    ch.eq(np.isfinite(gap),live>0,'mask')
    check(row,dict(episodes=len(starts(zone)),entry_ms=entry,scene_at_ms=onset,zero_ms=zero,
          deny_ms=deny,stable_ms=stable,still500=int(dwell),gap_mm=float(gap.min()) if c['target'] else None,
          overlap_ms=lower.sum(),high_ms=upper.sum(),occupied_ms=zone.sum()*.5))
    # A physics sample at the command edge has not responded yet. All pre-edge states must match.
    diff={}
    for key,data in values.items():
        idx=change(data,baseline[1][key]) if baseline else None
        diff[key+'_delta_ms']=None if idx is None else idx*(.5 if key=='q' else 20)
        if c['target']:
            if key=='q':need(idx>deny*2,'body responded before command')
            else:need(idx==deny//20,'earlier distinguishing signal '+key)
    if deny is not None:
        need(diff['q_delta_ms']==deny+.5,'unobserved plant delay')
        if entry is not None:
            need(bool(dwell)==(stable<=entry),'settle versus confirmed')
        if lower.any():
            need(time(sector,.5)==entry and sampled>entry and
                 (vis['pixel_ms'] is None or vis['pixel_ms']>entry),'earlier cue')
            need(upper.sum()==lower.sum()==deny-entry,'compound exposure')
    paths=[]
    for number in ([1,2] if c['target'] else []):
        m=live==number
        active=zone&m
        entered=time(active,.5)
        j=ch.first(active)
        go=float(overlap(active[:-1],enabled).sum())
        authorize=float(overlap(active[:-1],graph).sum())
        current=confirmed(entered,ok) if j is not None else None
        paths.append(dict(site=row['site'],kind=k,trace=row['trace'],pass_no=number,start_ms=time(m,.5),
            zone_ms=entered,events=len(starts(active)),inside_ms=float(active.sum()*.5),
            forward_m=float(f[j]) if j is not None else None,left_m=float(y[j]) if j is not None else None,
            held=int(current) if current is not None else None,high_ms=authorize,overlap_ms=go,
            gap_mm=float(gap[m].min()),strict_zone_ms=time(m&fine,.5),
            strict_overlap_ms=float(overlap((m&fine)[:-1],enabled).sum()),
            lead_ms=difference(entered,deny),settle_margin_ms=difference(entered,stable)))
    # Screen hypothetical extended coverage on unchanged traces. Treat as a warning deadline only.
    widened=(live>0)&(np.round(f,2)>=-.66)&(np.round(f,2)<=1.90)&(np.abs(np.round(y,2))<=1.10)
    _,earlier=tool_time(widened)
    hypothetical=earliest([earlier,vis['cue_tick_ms']])
    budget=difference(stable,deny)
    deadline=difference(entry,budget)
    # Distinguish loss before a sample from delay after it. No earlier sample is invented.
    captured=earliest([vis['pixel_ms'],sampled])
    instant=20*ceil(captured/20) if captured is not None else None
    send='none' if first_alarm is None else 'both' if arrival==vis['cue_tick_ms'] else 'range' if arrival==first_alarm else 'camera'
    audit.update(**diff,scene_ms=onset,sector_ms=time(sector,.5),frame_ms=vis['pixel_ms'],
        cue_ms=vis['cue_tick_ms'],pair_ms=vis['pair_tick_ms'],sample_ms=sampled,received_ms=arrival,
        source=send,instant_ms=instant,instant_margin_ms=difference(deadline,instant),
        unsampled_ms=(sampled-entry if lower.sum() else None),
        transit_ms=(arrival-sampled if lower.sum() else None),
        entry_ms=entry,deny_ms=deny,zero_ms=zero,stable_ms=stable,
        lead_ms=difference(entry,deny),settle_margin_ms=difference(entry,stable),settled=int(dwell),
        hi_ms=float(upper.sum()),exec_ms=float(lower.sum()),fine_ms=float(strict.sum()),
        gap_mm=float(gap.min()) if onset is not None else None,budget_ms=budget,deadline_ms=deadline,
        entry_from_onset_ms=difference(entry,onset),onset_margin_ms=difference(deadline,onset),
        hypothetical_ms=hypothetical,hyp_lead_ms=difference(entry,hypothetical),
        hyp_margin_ms=difference(deadline,hypothetical),joint=int(row['joint']))
    return audit,paths,values


def collect(root):
    rows,ticks,cfg,hashes=read(root)
    summary=[]
    visits=[]
    for s in SITES:
        baseline=None
        for k in CASES:
            key=s,k
            head,passes,values=diagnose(root,rows[key],ticks[key],cfg['conditions'][k][s],hashes,baseline)
            if baseline is None:baseline=(head['trace'],values)
            summary.append(head)
            visits.extend(passes)
    return summary,visits


def group(label,rows):
    live=[r for r in rows if r['entry_ms'] is not None]
    overlap=[r for r in live if r['exec_ms']>0]
    return dict(group=label,n=len(rows),live=len(live),no_entry=len(rows)-len(live),passed=sum(t['joint'] for t in rows),
        camera=sum(r['source']=='camera' for r in rows),ranging=sum(r['source']=='range' for r in rows),
        both=sum(r['source']=='both' for r in rows),hits=len(overlap),onset=sum(r['entry_ms']==r['scene_ms'] for r in overlap),
        graph_ms=sum(r['hi_ms'] for r in rows),exec_ms=sum(r['exec_ms'] for r in rows),
        until_sample_ms=sum(r['unsampled_ms'] for r in overlap),after_sample_ms=sum(r['transit_ms'] for r in overlap),
        settled=sum(r['settled'] for r in live),fine_count=sum(r['fine_ms']>0 for r in rows),fine_ms=sum(r['fine_ms'] for r in rows),
        instant_late=sum(r['instant_ms']>r['entry_ms'] for r in live),
        hyp_late=sum(r['hyp_lead_ms']<0 for r in live),hyp_enough=sum(r['hyp_margin_ms']>=0 for r in live),
        instant_enough=sum(r['instant_margin_ms']>=0 for r in live),ideal_enough=sum(r['onset_margin_ms']>=0 for r in live))


def summary(rows,visits):
    arms=[group(b,[r for r in rows if r['kind']==b]) for b in CASES]
    live=[r for r in rows if r['target']]
    for b in ['avoid','around']:
        arms.append(group(b,[r for r in live if r['branch']==b]))
    need(len(rows)==49 and len(live)==42 and len(visits)==84,'records')
    total=group('target',live)
    passes=[]
    for n in [1,2]:
        entered=[r for r in visits if r['pass_no']==n and r['zone_ms'] is not None]
        passes.append(dict(number=n,entries=len(entered),events=sum(r['events'] for r in entered),
            held=sum(r['held'] for r in entered),intersections=sum(r['gap_mm']<=0 for r in entered),
            overlap=sum(r['overlap_ms']>0 for r in entered),ms=sum(r['overlap_ms'] for r in entered)))
    info=dict(manifest=MANIFEST,steps=len(rows)*28000,ticks=len(rows)*N,segments=len(visits),
        images=len(rows)*282,passes=passes,total=total,matching_prefix=len(live))
    return arms,info


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    rows,visits=collect(root)
    per_arm,report=summary(rows,visits)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    out.mkdir()
    for name,data in [('配对',rows),('横穿',visits),('分组',per_arm)]:
        table(out/(name+'.csv'),data)
    with (out/'统计.json').open('x') as f:
        print(json.dumps(report,indent=2,allow_nan=False,ensure_ascii=False),file=f)
