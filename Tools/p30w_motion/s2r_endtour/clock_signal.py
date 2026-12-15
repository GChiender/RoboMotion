"""Check measured pipeline order, eight alarms/hashes, and the actual first positive side."""
import re
from .clock_core import SIDES,BITS,OUT,WARM,require,digest
from .clock_inputs import inputs
from .clock_timing import timeline,budget

HEX=re.compile('[a-f0-9]{64}')
AUX=('prepared','released','regions','copied')
DAG=('due submit begin decoded resume primary lane initial0 initial2 feature post finish',
     'resume native feature','rear_due rear_start rear_decode rear_end decoded',
     'front_due front_start front_decode front_end decoded')
PARALLEL=('native prepared released regions feature','resume copied released','copied primary')
DIFFS={'service':('finish','begin'),'wait':('begin','submit'),'latency':('finish','submit'),
       'due_latency':('finish','due')}
HISTORY_KEYS=('seq','due_ns','rear_due_ns','front_due_ns','warm','index','order')

def audit_order(rows,plan,parallel):
    require(len(rows)==len(plan)>WARM and parallel in (0,1),'measurement count')
    chains=[s.split() for s in DAG+(PARALLEL if parallel else ())]
    slot_end={}
    times=[]
    origin=rows[0]['origin']
    require(int(origin)>0,'clock origin')
    for i,(r,p) in enumerate(zip(rows,plan,strict=True)):
        expected=dict(parallel=parallel,arm='overlap',affinity='8,10,12,14',load=0,origin=origin,
            early=1,warm=int(i<WARM),index=i-WARM,order=i,seq=p['jpeg'],due_ns=p['due'],
            rear_due_ns=p['rear'],front_due_ns=p['front'])
        require(all(r[k]==str(v) for k,v in expected.items()),f'schedule {i}')
        require(int(r['crops'])>=0 and all(r[b] in ('0','1') for b in BITS) and
            all(HEX.fullmatch(r[k]) for k in OUT[:4]),f'outputs {i}')
        t={k[:-3]:int(v) for k,v in r.items() if k.endswith('_ns') and v}
        require(parallel or all(not r[k+'_ns'] for k in AUX),'inactive branch')
        require(all(t[a]<=t[b] for steps in chains for a,b in zip(steps,steps[1:])) and
                t['begin']<t['decoded'] and t['due']<=max(t['rear_due'],t['front_due'])<=t['submit'],
                f'dependency {i}')
        require(all(t[k]==t[a]-t[b] for k,(a,b) in DIFFS.items()),f'durations {i}')
        slot=int(r['slot'])
        require(slot in (0,1) and t['begin']>=slot_end.get(slot,t['begin']),f'slot {i}')
        slot_end[slot]=t['finish']
        if i:
            prev=times[-1]
            require(all(t[target]>=prev[source] for target,source in
                      [('submit','submit'),('resume','feature'),('lane','initial2'),('post','finish')]),f'sequence {i}')
        times.append(t)
    return times

def alarms(row,t):
    positives=[t['initial'+s]-t['due'] for s in SIDES if int(row['first'+s+'_alarm'])]
    return min(positives,default=None)

def changes(r,base):
    if base is None:return None,None,None
    return tuple(sum(r[k]!=base[k] for k in section) for section in [OUT[:4],BITS,['crops']])

def view_diff(r,views,reset):
    # At the first warmup JPEG this runner starts without prior frames, unlike the full D sequence.
    terminals=flags=0
    for s,v in zip(SIDES,views,strict=True):
        terminals+=digest(dict(v,ego_valid=False) if reset else v)!=r['terminal'+s]
        for stage in ['first','full']:
            flags+=int(v[stage]['alarm'])!=int(r[stage+s+'_alarm'])
    return terminals,flags

def metrics(r,t,prev):
    both=max(t['rear_due'],t['front_due'])
    alarm=alarms(r,t)
    parallel=int(r['parallel'])
    return dict(adjustment=both-t['due'],lead=abs(t['front_due']-t['rear_due']),
        started=int(min(t['rear_start'],t['front_start'])<both),prepared=int(min(t['rear_end'],t['front_end'])<=both),
        launch=t['resume']-both,submit=t['submit']-both,handoff=t['resume']-t['decoded'],
        device=t['feature']-t['resume'],tail=t['finish']-t['feature'],after_join=t['finish']-both,alarm=alarm,
        primary=t['primary']-t['resume'],from_native=t['feature']-t['native'],lane_tail=t['feature']-t['initial2'],
        early_crop=int(bool(parallel and int(r['crops']) and t['released']<t['initial2'])),
        copy_wait=(t['released']-t['copied']) if parallel else None,prep_wait=(t['released']-t['prepared']) if parallel else None,
        queue_ns=t['begin']-t['submit'],decode_ns=t['decoded']-t['begin'],prior_gpu_ns=max(0,prev['feature']-t['decoded']),
        prior_post_ns=max(0,prev['finish']-t['feature']),alarm_join_ns=(alarm+t['due']-both if alarm is not None else None),
        alarm0_ns=t['initial0']-t['due'] if int(r['first0_alarm']) else None,
        alarm2_ns=t['initial2']-t['due'] if int(r['first2_alarm']) else None,**{k:int(r[k]) for k in BITS})

def audit(rows,frames,labels,parallel,prior=None,forecast=None):
    times=audit_order(rows,inputs(frames),parallel)
    ticks=timeline(frames,[t['finish']-t['due'] for t in times[WARM:]])
    n=len(prior) if prior else 0
    require(not n or WARM<n<=len(rows),'baseline coverage')
    if forecast:require(len(rows)-n==len(forecast),'prediction coverage')
    warm=[]
    for i,(r,t) in enumerate(zip(rows,times,strict=True)):
        key=int(r['seq'])
        rawterm,rawflags=view_diff(r,labels[key]['views'],i==0)
        if i<n:require(all(prior[i][k]==r[k] for k in HISTORY_KEYS),'same-order control')
        delta,flags,crop=changes(r,prior[i] if i<n else None)
        differences=dict(changes=delta,flags=flags,diff_crop=crop,source_terminal=rawterm,source_bits=rawflags)
        if i<WARM:
            warm.append(dict(index=i-WARM,measure_seq=key,**differences))
            continue
        forecast_row=forecast[i-n] if forecast and i>=n else None
        pd,pb,pc=changes(r,forecast_row)
        j=i-WARM
        tick=ticks[j]
        if forecast_row:
            require(key==int(forecast_row['measure_seq']) and int(forecast_row['index'])==j and
                int(forecast_row['seq'])==tick['seq'],'prediction order')
        tick.update(**metrics(r,t,times[i-1]),measure_seq=key,transfer_seq=frames[j]['transfer_seq'],
            crops=int(r['crops']),slot=int(r['slot']),predicted_digests=pd,predicted_bits=pb,predicted_crop=pc,
            **differences)
        tick.update(**budget(tick))
        require(tick['latency_ns']==tick['adjustment']+tick['launch']+tick['device']+tick['tail'] and
                tick['ready_ns']==t['finish']+frames[0]['rx_ns'] and
                tick['handoff']>=tick['prior_gpu_ns'] and tick['tail']>=tick['prior_post_ns'],'clock reconciliation')
    return ticks,warm,times
