"""Rebuild late-pair provenance, positive pulses and the unchanged 250 ms gate."""
from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
from .stream_core import eligible,slack,positive,STEP,TTL
from s2r_async.recorded import Original
from s2r_recovery import budget_replay as old
from s2r_visibility.scene_replay import camera,D
from s2r_reserve.fast_core import canonical
from s2r_visibility.window import spans,longest
from s2r_recovery.budget_replay import save,require,MS,digest

def signature(v):return hashlib.sha256(canonical(v).encode()).hexdigest()
def read(p):
    with p.open() as f:
        return [{k:(v if k=='arm' or k.endswith(('detail','signature')) else int(v)) for k,v in row.items()} for row in csv.DictReader(f)]

def limits(session,rows,frames):
    out=[]
    for i in range(1,len(rows)):
        p=rows[i-1];r=rows[i]
        f=frames[2*i:2*i+2]
        first,last=sorted(f,key=lambda m:m['host_ns'])
        dq=max(v['stamp_ns']+v['dequeue_ns'] for v in f)
        require(r['received_ns']==last['host_ns'],'arrival')
        data=slack(p['stamp_ns'],p['conversion_ns'],r['stamp_ns'],dq,last['host_ns'])
        require(data['interval_ns']+data['until_queue_ns']+data['remaining_path_ns']+data['slack_ns']==TTL-p['conversion_ns'],'budget')
        item=dict(session=session,seq=r.get('source_seq',i),prev_stamp_ns=p['stamp_ns'],guard_ns=p['conversion_ns'],
                  stamp_ns=r['stamp_ns'],first=first['camera'],last=last['camera'],first_rx_ns=first['host_ns'],
                  first_slack_ns=data['deadline_ns']-first['host_ns'],last_rx_ns=last['host_ns'],both_dequeued_ns=dq,
                  skew_ns=r['skew_ns'],strict=int(r['strict_links']),**data)
        for v in f:
            tag=v['camera']
            for col in ('v4l2_ns','board_ns','host_ns','dequeue_ns','stamp_ns','sha256'):item[tag+'_'+col]=v[col]
            require(max(x['host_ns'] for x in v['refs'].values())<=v['host_ns'],'noncausal link')
        out.append(item)
    return out

def position(item,arm,src,frames,gpu,ref,prev,terminal,preview):
    i=item['seq']
    r=src[i];pair=frames[2*i:2*i+2];done=item['done_ns']
    alerts=positive(item)
    pulse=None
    if preview:
        shift=item['shift_ns']
        j=preview['side']//2
        hint=preview['at_ns']-shift
        later=preview['pair_start_ns']-shift
        require(preview['seq']==i and item['v%d_infer_ns'%(2*j)]<=preview['begin_ns']-shift<=hint<=later
                and max(item[k+'_end_ns'] for k in ('v0','v2'))<=later<=min(item[k+'_first_ns'] for k in ('v0','v2')),'preview timing')
        known=gpu[i]['views'][j]['first']
        if 'elapsed_ns' in preview:
            elapsed=preview['begin_ns']-shift-item['v%d_due_ns'%(2*j)]
            require(elapsed==preview['elapsed_ns'] and bool(preview['signature'])==eligible(elapsed,bool(preview['blocked'])),'cutoff')
            require(preview['signature'] or not(preview['alarm'] or preview['person']),'skipped positive')
        pulse=int(preview['signature']==signature(known)) if preview['signature'] else None
        if preview['alarm'] or preview['person']:
            alerts.append([hint,bool(preview['person']),'video%d'%(j*2)])
    require(prev<done and i==r['seq'],'order')
    gap=done-prev if prev else 0
    errors=old.issues(done-r['stamp_ns'],r['conversion_ns'],gap,r['skew_ns']+sum(y['uncertainty_ns'] for y in pair))
    if done>=terminal:errors.append('telemetry_ended')
    changed=internal=lost=extra=human_lost=human_extra=0
    for j,view in enumerate(gpu[i]['views']):
        f=pair[j];tag='v%d_'%(2*j)
        c=lambda k:item[tag+k]
        require(f['host_ns']==c('due_ns')<=c('arr_ns')<=c('begin_ns')<c('end_ns')<=c('infer_ns')<=c('first_ns')<=done,'future')
        require(c('match_view')==int(signature(view)==c('signature')),'signature')
        changed+=1-c('match_view')
        internal+=int(ref[tag+'detail']!=c('detail'))
        lost+=int(view['full']['alarm'] and not c('final'))
        extra+=int(c('final') and not view['full']['alarm'])
        human=bool(view['first']['near'] or view['first']['uncertain'])
        human_lost+=int(human and not c('people'))
        human_extra+=int(c('people') and not human)
        errors.extend(f['invalid'])
        if not c('match_view'):errors.append('unverified_view')
    if pulse==0:errors.append('unverified_preview')
    if not arm.startswith('one') or preview:
        require(changed==0 and internal==0,'paired result changed')
    updated=dict(r,ready_ns=done,early=sorted(alerts),age_ns=done-r['stamp_ns'],gap_ns=gap,invalid=sorted(set(errors)))
    earliest=min([e[0] for e in alerts],default=done)
    risk=min([e[0] for e in alerts if e[1]],default=done)
    rx=r['received_ns'];deadline=r['stamp_ns']+TTL-r['conversion_ns']
    record=dict(arm=arm,seq=i,received_ns=rx,first_ns=earliest,people_ns=risk,done_ns=done,deadline_ns=deadline,
                tip=int(bool(alerts)),risk_tip=int(any(e[1] for e in alerts)),alert_ns=earliest-rx,
                full_ns=done-rx,matching_preview=pulse,changed=changed,internal=internal,lost=lost,extra=extra,
                human_lost=human_lost,human_extra=human_extra,strict=int(r['strict_links']),flags='|'.join(sorted(set(errors))))
    return record,updated

def simulate(arm,series,faults,origin):
    times=np.array([r['ready_ns'] for r in series])
    deadlines=np.array([r['stamp_ns']+TTL-r['conversion_ns'] for r in series])
    faults=[(t,k)for t,k in faults if series[0]['stamp_ns']<=t<=times[-1]]
    out=[]
    for phase in range(20):
        start=origin+phase*MS
        gate=Original(series,'early',faults)
        permits=delivered=alerts=telemetry=0
        first=None
        for at in range(old.tick(int(times[0]),start),int(times[-1])+STEP,STEP):
            v=gate.tick(at)
            permits+=int(v['admit']);delivered+=len(v['full']);alerts+=len(v['alerts']);telemetry+=len(v['telemetry'])
            if first is None and v['invalid']:first=v['issues'][0]
        require(delivered==576 and alerts==sum(len(r['early'])for r in series) and
            telemetry==len(faults)+sum(len(r['invalid']) for r in series),'lost event')
        out.append(dict(arm=arm,phase_ms=phase,permits=permits,delivered=delivered,alerts=alerts,issues=telemetry,
                    first_fault=first,max_chain=longest(spans(times,deadlines,start))))
    return out

def run(root,dest):
    camera.offline()
    for file,sha in old.HASH.items():require(digest(file)==sha,'frozen clock')
    cr,cf,_,_=old.load('C')
    rows,frames,faults,terminal=old.load('D')
    tools=Path(__file__).parent
    gpu=old.read(D/'gpu.jsonl')
    clocks=limits('C',cr,cf)+limits('D',rows,frames)
    save(dest/'交接.csv',clocks)
    save(dest/'迟到.csv',[r for r in clocks if r['gap']])
    measured=read(root/'逐路.csv')
    meta=json.loads((root/'启动.json').read_text())
    require(meta['code']==digest(tools/'stream_gpu.py') and meta['manifest']==camera.f.MANIFEST and
        meta['reference']==old.HASH[D/'gpu.jsonl'] and meta['frozen']==camera.f.LOCK,'runner')
    arms=['pair1','one1','one2','pair2']
    if meta['arms']==arms:
        extra=json.loads((root/'补测启动.json').read_text())
        require(extra['code']==digest(tools/'stream_pilot.py') and extra['runner']==meta['code'] and
            extra['manifest']==meta['manifest'] and extra['reference']==meta['reference'] and extra['frozen']==meta['frozen'],'preview version')
        measured+=read(root/'复判.csv')
        alerts=read(root/'预警.csv')
        arms.append('onePreview')
        require(len(alerts)==584,'pilot count')
        bounded=json.loads((root/'限时启动.json').read_text())
        require(bounded['code']==digest(tools/'stream_bounded.py') and bounded['runner']==meta['code'] and
            bounded['manifest']==meta['manifest'] and bounded['reference']==meta['reference'] and bounded['frozen']==meta['frozen'],'bounded version')
        measured+=read(root/'限时复判.csv')
        cutoff=read(root/'限时预警.csv')
        arms.append('oneBounded')
        require(len(cutoff)==584,'bounded count')
    else:raise ValueError('arm schedule')
    byarm={k:[r for r in measured if r['arm']==k]for k in arms}
    require(len(measured)==len(arms)*584,'total')
    allrows=[];gates=[];summary=[]
    for arm,group in byarm.items():
        require([v['seq']for v in group]==list(range(4465,5049)) and all(v['warm']==int(v['seq']<4473) for v in group),'segment')
        run=[];table=[]
        prev=group[7]['done_ns']
        for ix,r in enumerate(group[8:],8):
            preview=alerts[ix] if arm=='onePreview' else cutoff[ix] if arm=='oneBounded' else None
            if arm=='oneBounded':
                require(preview['blocked']==int(bool(group[ix-1]['v0_alarm'] or group[ix-1]['v2_alarm'])),'prior only')
            rec,item=position(r,arm,rows,frames,gpu,byarm['pair1'][ix],prev,terminal,preview)
            prev=r['done_ns']
            table.append(rec);run.append(item)
        allrows+=table
        phases=simulate(arm,run,faults,rows[4473]['ready_ns'])
        gates+=phases
        def stats(col,mask=None):
            x=np.array([r[col] for r in table if not mask or r[mask]])/MS
            return {col+'_'+k:round(float(v),4) for k,v in zip(['median_ms','p95_ms','max_ms'],np.percentile(x,[50,95,100]))}
        diff=[b['done_ns']-a['deadline_ns'] for a,b in zip(table,table[1:])]
        summary.append(dict(arm=arm,**stats('alert_ns','tip'),**stats('full_ns'),
                **{k:sum(v[k]for v in table)for k in ('tip','risk_tip','changed','internal','lost','extra','human_lost','human_extra')},
                bridges=sum(v<=0 for v in diff),expired=sum(v['done_ns']>v['deadline_ns']for v in table),
                preview_count=sum(v['matching_preview'] is not None for v in table),preview_unmatched=sum(v['matching_preview']==0 for v in table),permits=sum(p['permits'] for p in phases),
                max_chain=max(p['max_chain'] for p in phases),first_fault='|'.join(sorted(set(p['first_fault'] or ''for p in phases)))))
        print(summary[-1],flush=True)
    source=dict(scripts={v.name:digest(v)for v in sorted(tools.glob('stream_*.py'))},
         streams={str(k):v for k,v in old.HASH.items()},thresholds=dict(ttl_ns=TTL,callback_ns=STEP),
         inputs={v:digest(root/v)for v in ['逐路.csv','复判.csv','限时复判.csv','预警.csv','限时预警.csv','启动.json','补测启动.json','限时启动.json']},
         device='P30W-C0-HW0D3',offline_only=True,warmup=[4465,4472],clip=[4473,5048])
    with (dest/'依据.json').open('x') as fp:json.dump(source,fp,ensure_ascii=False,indent=2)
    save(dest/'逐对.csv',allrows);save(dest/'门控.csv',gates);save(dest/'汇总.csv',summary)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
