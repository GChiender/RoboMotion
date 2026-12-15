"""Audit true exposure windows and published states. All intervals are half-open."""
from .camera_scene import need

def intervals(rows,index):
    clock=[r[0] for r in rows]
    need(len(rows)==400 and clock==list(range(clock[0],clock[0]+20000,50)),'missing exposures')
    seq=[]
    for t,at,*rest in rows:
        result=rest[index]
        quality=result['quality']
        warning=result['warning']
        need(quality in ('ok','uncertain') and warning in (0,1) and
             not(quality=='uncertain' and warning),'quality')
        state='uncertain' if quality=='uncertain' else 'alarm' if warning else 'clear'
        need(at-20<t+80<=at and at%20==0,'delivery')
        if not seq or seq[-1]['state']!=state:
            seq.append(dict(state=state,exposure_ms=t,begin_ms=at,frames=0))
        seq[-1]['frames']+=1
    for g,nxt in zip(seq,seq[1:]+[dict(begin_ms=rows[-1][1]+20)]):
        g['end_ms']=nxt['begin_ms']
    need(sum(g['frames'] for g in seq)==400,'clock')
    return seq

def timing(seq,on,end,deadline):
    # A positive must be from a genuine current exposure, not an old image or empty false alarm.
    seen=next((s['begin_ms'] for s in seq if s['state']=='alarm' and
               on<=s['exposure_ms'] and s['begin_ms']<end),None)
    failed=next((s['begin_ms'] for s in seq if s['state']=='uncertain'),None)
    lead=deadline-seen if seen is not None else None
    early=lead is not None and lead>=500
    return dict(warning_ms=seen,lead_ms=lead,miss=int(seen is None),pre500=int(early),
                valid500=int(early and (failed is None or failed>seen)))

def score(r,c,view,paint,frames,digest,xml):
    target='twin' if paint else 'red' if c['target'] else 'empty'
    ref=c['reference']
    entry=float(r['entry_ms']) if r['entry_ms'] else None
    onset=ref-1648
    end=ref+1440
    deadline=min(ref,entry) if entry is not None else ref
    live=[x for x in frames if x[5]]
    need((bool(live)==c['target']) and all(f[4]>=f[3]>=0 for f in live),'invalid labels')
    first=next((x[0] for x in live if x[3]>0 and x[0]<end),None)
    last=max((x[0] for x in live if x[3]>0),default=None)
    alone=sum(x[4] for x in live)
    seen=sum(x[3] for x in live)
    need(not live or alone>0,'unobservable')
    data=[]
    events=[]
    for idx,det in [(-2,'original'),(-1,'paint')]:
        seq=intervals(frames,idx)
        identity=dict(site=r['site'],kind=r['kind'],deg=view,target=target,detector=det)
        row=dict(**identity,trace=r['trace'],geometry=xml,image=digest,frames=len(frames),
            first_capture=frames[0][0],last_capture=frames[-1][0],first_effect=seq[0]['begin_ms'],
            end_effect=seq[-1]['end_ms'],body_roi=sum(x[2]>0 for x in frames),
            body_max=max(x[2] for x in frames),present=len(live),partial=sum(0<x[3]<x[4] for x in live),
            hidden=sum(x[3]==0<x[4] for x in live),target_px=alone,visible_px=seen,lost_px=alone-seen,
            visible_ms=first,last_visible_ms=last,
            unknown_ms=next((z['begin_ms'] for z in seq if z['state']=='uncertain'),None),
            n_unknown=sum(z['frames'] for z in seq if z['state']=='uncertain'),
            n_alarm=sum(z['frames'] for z in seq if z['state']=='alarm'),
            false_events=sum(z['state']=='alarm' for z in seq) if not live else None,
            false_ms=sum(z['end_ms']-z['begin_ms'] for z in seq if z['state']=='alarm') if not live else None,
            onset_ms=onset if live else None,reference_ms=ref if live else None,entry_ms=entry,
            deadline_ms=deadline if live else None)
        stats=timing(seq,onset,end,deadline)
        sec=timing(seq,ref+2540,ref+3980,ref+2540)
        for tag,d in [('',stats),('reverse_',sec)]:
            row.update({tag+k:v if live else None for k,v in d.items()})
        row['fixed500']=int(stats['warning_ms'] is not None and ref-stats['warning_ms']>=500) if live else None
        row['actual_lead_ms']=entry-stats['warning_ms'] if live and stats['warning_ms'] is not None and entry is not None else None
        row['actual500']=int(row['actual_lead_ms'] is not None and row['actual_lead_ms']>=500) if live and entry is not None else None
        data.append(row)
        events.extend(dict(**identity,piece=i+1,**z) for i,z in enumerate(seq))
    return data,events
