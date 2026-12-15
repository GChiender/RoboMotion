"""Post-hoc local delay analysis. No model predictions, labels or clocks are rescheduled."""
from bisect import bisect_right
from collections import defaultdict
from statistics import median
from .clock_core import WARM,require
from .clock_signal import alarms
from .clock_timing import elapsed

# Event, residual duration, immediate prerequisites. Earlier events use absolute times
# relative to origin. prev_* denotes the preceding pair; slot_free the last same worker.
PATHS=[
  (f'{name}_{stage}',f'{name}_{stage}',(f'{name}_{prior}',))
  for name in ('rear','front')
  for stage,prior in [('start','due'),('decode','start'),('end','decode')]
]+[
 ('submit','offer',('rear_due','front_due')),
 ('begin','worker',('submit','slot_free')),
 ('decoded','decoded',('begin','rear_end','front_end')),
 ('resume','gpu_release',('decoded','prev_feature')),
 ('copied','primary_copy',('resume',)),
 ('primary','primary_head',('copied',)),
 ('lane','lane_release',('primary','prev_initial2')),
 ('initial0','lane_rear',('lane',)),
 ('initial2','lane_front',('initial0',)),
 ('native','native',('resume',)),
 ('prepared','prepare',('native',)),
 ('released','crop_release',('prepared','copied')),
 ('regions','regions',('released',)),
 ('feature','join',('initial2','regions')),
 ('post','post_release',('feature','prev_finish')),
 ('finish','policy',('post',))]

def stamps(t,prev,slot):
    # A new worker has no preceding result to block it.
    return dict(t,prev_feature=prev['feature'],prev_initial2=prev['initial2'],prev_finish=prev['finish'],
                slot_free=slot['finish'] if slot else t['due'])

def segments(t,prev,slot):
    marks=stamps(t,prev,slot)
    parts={key:marks[event]-max(marks[k] for k in deps) for event,key,deps in PATHS}
    require(min(parts.values())>=0,'negative residual')
    return parts

def rebuild(t,prev,slot,stages):
    marks=stamps(t,prev,slot)
    for event,key,deps in PATHS:
        marks[event]=max(marks[k] for k in deps)+stages[key]
    return marks

def controls(rows):
    samples=defaultdict(list)
    matches=[]
    for i,t in enumerate(rows):
        peers=samples[t['measure_seq'],t['crops']]
        peers.append(i)
        matches.append(peers)
    return [[k for k in group if k!=i] for i,group in enumerate(matches)]

def context(slots):
    last={}
    result=[]
    for i,slot in enumerate(slots):
        result.append(last.get(slot))
        last[slot]=i
    return result

def pick(ticks):
    top=defaultdict(list)
    for tag,key,reverse in [('slack','slack_ns',False),('first','alarm',True),('finish','latency_ns',True)]:
        ids=[i for i,x in enumerate(ticks) if x[key] is not None]
        for rank,i in enumerate(sorted(ids,key=lambda n:ticks[n][key],reverse=reverse)[:10],1):
            top[i].append(f'{tag}-{rank}')
    return dict(sorted(top.items()))

def resource(samples,origin):
    when=[int(x['time_ns'])-origin for x in samples]
    require(len(samples)>=2 and all(a<b for a,b in zip(when,when[1:])),'monitor timeline')
    def around(t):
        j=bisect_right(when,t)
        d={}
        for name,id_ in [('prior',j-1),('next',j)]:
            item=samples[id_] if 0<=id_<len(samples) else None
            d[name+'_offset_ns']=when[id_]-t if item else None
            for k in ('gpu','mhz','watts','temp'):
                d[name+'_'+k]=float(item[k]) if item else None
        return d
    return around

def experiment(start,segment,value,rows,times,prior,parts,ticks,stop):
    # Hold all input times, slot assignments, prior results and other residuals fixed.
    edited={}
    use=[]
    last=ticks[start]['prev_commit_ns']
    for j in range(start,stop):
        i=j+WARM
        slot=prior[i]
        donor=edited.get(slot,times[slot]) if slot is not None else None
        values=parts[j] if j>start else {**parts[j],segment:value}
        q=rebuild(times[i],edited.get(i-1,times[i-1]),donor,values)
        edited[i]=q
        t=ticks[j]
        total=q['finish']-q['due']
        sim=elapsed(t['previous_ns'],t['rx_ns']+total,last)
        last=sim['commit_ns']
        use.append(dict(seq=t['seq'],lag_ns=total,first=alarms(rows[i],q),**sim))
    return use

def tail(rows,ticks,times,samples):
    slots=context([int(x['slot']) for x in rows])
    peers=controls(ticks)
    near=resource(samples,int(rows[0]['origin']))
    parts=[]
    # Exact reconstruction is checked for every scored pair, not only extreme cases.
    for i in range(WARM,len(rows)):
        s=times[slots[i]] if slots[i] is not None else None
        arg=(times[i],times[i-1],s)
        d=segments(*arg)
        marks=rebuild(*arg,d)
        require(all(marks[k]==times[i][k] for k,_,_ in PATHS),'dependency reconstruction')
        parts.append(d)
    windows=[]
    variants=[]
    for j,tags in pick(ticks).items():
        t=ticks[j]
        end=min(len(ticks),j+3)
        fixed=dict(focus=t['seq'],tags='|'.join(tags))
        for k in range(max(0,j-2),end):
            i=k+WARM
            other=ticks[k]
            past=slots[i]
            slot_block=0 if past is None else max(0,times[past]['finish']-times[i]['submit'])
            windows.append(dict(**fixed,relative=k-j,seq=other['seq'],measure_seq=other['measure_seq'],
                crops=other['crops'],slack_ns=other['slack_ns'],latency_ns=other['latency_ns'],alarm=other['alarm'],
                source_gap_ns=other['source_gap_ns'],sides_ns=other['sides_ns'],dequeue_ns=other['dequeue_ns'],
                transfer_ns=other['transfer_ns'],adjustment=other['adjustment'],source_age_ns=other['source_age_ns'],
                phase_loss_ns=other['phase_loss_ns'],after_join=other['after_join'],tick_wait_ns=other['tick_wait_ns'],
                publish_wait_ns=other['publish_wait_ns'],
                age_ns=other['age_ns'],prior_slot_ns=slot_block,prior_gpu_ns=other['prior_gpu_ns'],
                prior_post_ns=other['prior_post_ns'],critical='regions' if times[i]['regions']>times[i]['initial2'] else 'lane',
                **parts[k],**near(times[i]['finish'])))
        for component,actual in parts[j].items():
            refs=peers[j]
            values=dict(control_ns=None,first_gain_ns=None,finish_gain_ns=None,slack_gain_ns=None,use_gain_ns=None,
                post_slack_ns=None,post_late=None,next_gain_ns=None,next2_gain_ns=None)
            if refs:
                mid=int(median(parts[k][component] for k in refs))
                changed=experiment(j,component,mid,rows,times,slots,parts,ticks,end)
                onset=changed[0]['first']
                values.update(control_ns=mid,first_gain_ns=None if onset is None else t['alarm']-onset,
                    finish_gain_ns=t['latency_ns']-changed[0]['lag_ns'],slack_gain_ns=changed[0]['slack_ns']-t['slack_ns'],
                    use_gain_ns=t['use_ns']-changed[0]['use_ns'],post_slack_ns=changed[0]['slack_ns'],post_late=changed[0]['late'])
                for off,name in [(1,'next_gain_ns'),(2,'next2_gain_ns')]:
                    if len(changed)>off:values[name]=ticks[j+off]['latency_ns']-changed[off]['lag_ns']
                if actual==mid:
                    require(all(ticks[j+d]['latency_ns']==c['lag_ns'] and ticks[j+d]['use_ns']==c['use_ns']
                        for d,c in enumerate(changed)),'unchanged timing drift')
            variants.append(dict(**fixed,component=component,observed_ns=actual,controls=len(refs),
                control_seq='|'.join(str(ticks[k]['seq']) for k in refs),**values))
    return windows,variants
