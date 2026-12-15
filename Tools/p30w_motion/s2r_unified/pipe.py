"""Offline queue bounds. All camera pairs must finish in sequence, nothing is discarded."""
from s2r_async.lease import STEP, TTL, MS


def validate(job):
    lag,decode,joint=job
    if len(lag)!=2 or len(decode)!=2 or any(type(v)!=int or v<0 for v in (*lag,*decode,joint)):
        raise ValueError('two ordered lanes, nonnegative integer durations')


def latest(deadlines,jobs):
    """Return latest allowed per-lane receipt with all serial work obligations retained."""
    if not jobs or len(deadlines)!=len(jobs):
        raise ValueError('coverage')
    gpu=deadlines[-1]
    lane=[gpu,gpu]
    bounds=[]
    for d,job in zip(reversed(deadlines),reversed(jobs)):
        validate(job)
        lag,dec,work=job
        gpu=min(gpu,d)-work
        lane=[min(gpu,end)-dt for end,dt in zip(lane,dec)]
        bounds.append(tuple(b-a for a,b in zip(lag,lane)))
    return bounds[::-1]


def completed(arrivals,jobs):
    """Forward solve using two nonpreemptible decoders and one shared final stage."""
    if not jobs or len(arrivals)!=len(jobs):
        raise ValueError('coverage')
    gpu=0
    lanes=[0,0]
    result=[]
    for pair,job in zip(arrivals,jobs):
        validate(job)
        if len(pair)!=2 or any(type(v)!=int or v<0 for v in pair):
            raise ValueError('receipt')
        lag,dec,work=job
        lanes=[max(busy,rx+a)+b for busy,rx,a,b in zip(lanes,pair,lag,dec)]
        gpu=max(gpu,*lanes)+work
        result.append(gpu)
    return result


def jobs_from(gpu,rate=1):
    """Extract non-overlapping intervals from replay clocks. Scale as a sensitivity test."""
    if type(rate)!=int or rate<=0:
        raise ValueError('rate')
    def scale(x):
        if x<0:
            raise ValueError('overlap')
        return (x+rate-1)//rate
    last_end=[0,0]
    last_done=0
    jobs=[]
    for g in gpu:
        due,arr,begin,end=[g[k] for k in ('due','arr','begin','end')]
        lag=tuple(scale(a-b) for a,b in zip(arr,due,strict=True))
        dec=tuple(scale(b-max(a,p))+scale(c-b)
                  for a,b,c,p in zip(arr,begin,end,last_end,strict=True))
        work=scale(g['infer']-max(last_done,*end))+scale(g['done']-g['infer'])
        last_end=end
        last_done=g['done']
        jobs.append((lag,dec,work))
    return jobs


def project(gpu,arrivals,hints,rate):
    """Keep each archived early hint on the same side of its own decision time."""
    done=completed(arrivals,jobs_from(gpu,rate))
    out=[]
    for finish,g,times in zip(done,gpu,hints,strict=True):
        dt=g['done']-g['infer']
        start=finish-(dt+rate-1)//rate
        if any(not g['infer']<=t<=g['done'] for t in times):
            raise ValueError('early hint order')
        shifted=[start+(t-g['infer']+rate-1)//rate for t in times]
        out.append((start,shifted,finish))
    return out
