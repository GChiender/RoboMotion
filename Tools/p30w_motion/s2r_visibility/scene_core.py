"""Offline event-level diagnostic only."""
MS=1_000_000
def silent(rows,early=True,gap=250):
    runs=[]
    start=last=None
    def flush():
        if start is not None:
            runs.append((start['seq'],last['seq'],(min(last['t0'],last['t2'])-min(start['t0'],start['t2']))/MS))
    for r in rows:
        if r['full'] or early and r['first']:
            flush()
            start=last=None
        else:
            if last is None or last['seq']+1!=r['seq'] or any(not 0<r[k]-last[k]<=gap*MS for k in ('t0','t2')):
                flush()
                start=r
            last=r
    flush()
    return runs

def reason_mask(status):
    fields={'obstacle':1,'uncertain_person':2,'near_person':4,'unresolved_preexisting_warning':8}
    result=0
    for reason in status['alarm_reasons']:
        if reason not in fields:raise ValueError('unknown reason')
        result|=fields[reason]
    if bool(result)!=status['alarm']:raise ValueError('inconsistent alarm')
    return result

def signed(x):return (x+180)%360-180
def nearest(refs,x,offset=0):
    return min(refs,key=lambda k:(abs(signed(x+offset-refs[k])),k))
def eligible(a,b):
    return bool(a[1] and b[1] and abs(signed(a[0]-b[0]))<=5)
