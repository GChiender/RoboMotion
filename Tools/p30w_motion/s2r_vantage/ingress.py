"""Conditional timing scenarios on the unmodified D acquisition clock, no device access."""
import sys,json,csv,hashlib
from pathlib import Path
from itertools import groupby
from statistics import median

D=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/本台图像时序01')
MS=10**6


def require(valid):
    if not valid:raise ValueError('invalid stage or chronological sequence')


def arrival(pair,cut):
    require(len(pair)==2 and (cut=='post' or cut>=0))
    times=[]
    for r in pair:
        stamp,dq,end=r['stamp_ns'],r['dequeue_ns'],r['host_ns']
        require(0<=dq<=end-stamp)
        times.append(stamp+dq if cut=='post' else end-min(cut,dq))
    return max(times)


def finish(received,work):
    require(len(received)==len(work) and all(w>=0 for w in work))
    t=0
    times=[]
    for r,w in zip(received,work):
        t=max(r,t)+w
        times.append(t)
    return times


def budget(stamp,guard,ready):
    return stamp+250*MS-guard-ready


def rows(source):
    pin=source/'SHA256SUMS'
    def digest(p):
        with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
    require(digest(pin)=='c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6')
    hashes={s:h for h,s in (v.split('  ',1) for v in pin.read_text().splitlines())}
    for name in ['frames.jsonl','full.jsonl','handoffs.csv']:
        require(digest(source/name)==hashes[name])
    pairs=[json.loads(v) for v in (source/'full.jsonl').read_text().splitlines()]
    images=[json.loads(v) for v in (source/'frames.jsonl').read_text().splitlines()]
    with (source/'handoffs.csv').open(encoding='utf-8-sig') as fh:prev=list(csv.DictReader(fh))
    require(len(prev)==5300 and len(images)==2*len(pairs)==10602)
    work=[];frames=[]
    for i,r in enumerate(pairs):
        two=images[2*i:2*i+2]
        require(r['seq']==i and [(v['seq'],v['camera']) for v in two]==[(i,'video0'),(i,'video2')])
        require(r['stamp_ns']==min(x['stamp_ns'] for x in two) and r['received_ns']==arrival(two,0))
        frames.append(two)
        work.append(r['ready_ns']-max(r['received_ns'],pairs[i-1]['ready_ns'] if i else 0))
    for kind,cut in [('base',0),('no_post','post'),('no_work',0)]+[('cut'+str(ms),ms*MS) for ms in (20,40,60,80,90,100)]:
        recv=[arrival(p,cut) for p in frames]
        ready=finish(recv,[0]*len(work) if kind=='no_work' else work)
        margins=[budget(r['stamp_ns'],r['conversion_ns'],t) for r,t in zip(pairs[:-1],ready[1:],strict=True)]
        if kind=='base':
            require(ready==[r['ready_ns'] for r in pairs])
            require(margins==[int(r['budget_after_next_full_ns']) for r in prev])
        for group,indices in [('all',range(5300)),('action',range(4473,5048))]:
            values=[margins[i] for i in indices]
            eligible=[not pairs[i]['invalid'] and not pairs[i+1]['invalid'] and pairs[i]['strict_links'] and
                      pairs[i+1]['strict_links'] and margins[i]>=20*MS for i in indices]
            yield dict(arm=kind,region=group,n=len(values),median_ms=median(values)/MS,
                before=sum(x>=0 for x in values),phase_safe=sum(x>=20*MS for x in values),
                original_valid=sum(eligible),max_streak=max((len(list(g)) for k,g in groupby(eligible) if k),default=0),
                min_ms=min(values)/MS,rx_median_ms=median(recv[i+1]-pairs[i+1]['stamp_ns'] for i in indices)/MS)


if __name__=='__main__':
    data=list(rows(D))
    with Path(sys.argv[1]).open('x',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader();w.writerows(data)
