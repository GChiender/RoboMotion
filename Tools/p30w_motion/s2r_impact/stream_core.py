"""Pair-only dispatch and first-view positive-only dispatch."""
def dispatch(decoded,single):
    if set(decoded)-{0,1} or any(type(t)!=int or t<0 for t in decoded.values()):
        raise ValueError('invalid decode')
    if single:return sorted(decoded,key=lambda j:(decoded[j],j))
    return [0,1] if len(decoded)==2 else []

from s2r_async.lease import TTL,STEP

def slack(prev,guard,stamp,dq,rx):
    if any(type(x)!=int for x in (prev,guard,stamp,dq,rx)) or not(0<=guard<=TTL and 0<=prev<stamp<=dq<=rx):
        raise ValueError('bad time')
    deadline=prev+TTL-guard
    return dict(deadline_ns=deadline,interval_ns=stamp-prev,until_queue_ns=dq-stamp,
        remaining_path_ns=rx-dq,queue_slack_ns=deadline-dq,slack_ns=deadline-rx,
        gap=int(rx>deadline),all_phases=int(rx+STEP<=deadline))

def positive(row):
    result=[]
    for side in ('0','2'):
        tag='v'+side+'_'
        t=row[tag+'first_ns']
        alarm,person=row[tag+'alarm'],row[tag+'people']
        if not (0<=row[tag+'due_ns']<=t<=row['done_ns'] and alarm in (0,1) and person in (0,1)):
            raise ValueError('invalid alert')
        if alarm or person:result.append([t,bool(person),'video'+side])
    return sorted(result)

def eligible(elapsed_ns,blocked):
    return type(elapsed_ns)==int and 0<=elapsed_ns<=8_000_000 and blocked is False
