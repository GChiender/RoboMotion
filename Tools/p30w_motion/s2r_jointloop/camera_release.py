"""Join actually completed outputs with the source clocks, preserving positives even if expired."""
from pathlib import Path
from itertools import islice
import csv,json,sys
from s2r_rgb.inputs import MS,require,jsonl,write,lines
from s2r_contact.rgb_play import check_arrivals


def issues(age,error,gap,sync_upper):
    flags=[]
    if not (0<=age and 0<=error<=MS and age+error<=250*MS):flags.append('age')
    if not 0<=gap<=250*MS:flags.append('gap')
    if not 0<=sync_upper<=10*MS:flags.append('sync')
    return flags


def region(pair):
    from s2r_transfer.sessions import CASES
    start,end,_=CASES['D27']
    q=pair[0]['seq']
    within=[start<=r['board_ns']<end for r in pair]
    if all(within):return 'D27'
    if any(within):return 'D27_boundary'
    if 4473<=q<=5048:return 'main'
    if q<4473:return 'before'
    return 'after'


def aligned(raw,frames,terminal):
    out=[]
    prev=0
    for r in raw:
        q=r['seq']
        pair=frames[2*q:2*q+2]
        check_arrivals(r['due'],r['arr'],r['begin'],r['end'],r['infer'],r['first'],r['complete'],r['done'])
        require(prev<r['infer'] and [x['host_ns'] for x in pair]==r['due'],'clock or pair')
        require(all(f['sha256']==v['sha256'] and f['camera']==v['camera'] and f['seq']==q
               for f,v in zip(pair,r['views'],strict=True)),'image id')
        t=min(x['stamp_ns'] for x in pair)
        d=max(x['uncertainty_ns'] for x in pair)
        skew=abs(pair[0]['board_ns']-pair[1]['board_ns'])
        gap=r['done']-prev if prev else 0
        flags=issues(r['done']-t,d,gap,skew+sum(x['uncertainty_ns'] for x in pair))
        for f in pair:flags+=f['invalid']
        if r['done']>=terminal:flags.append('telemetry_ended')
        hints=[];full=[];header=[]
        for at,v in zip(r['first'],r['views']):
            a=v['first']
            if a['alarm']:hints.append([at,bool(a['near'] or a['uncertain']),v['camera']])
            full.append(v['full'])
            header.append(dict(camera=v['camera'],sha256=v['sha256'],alarm=v['full']['alarm'],
                              near=v['full']['near'],uncertain=v['full']['uncertain']))
        out.append(dict(seq=q,batch=q,stamp_ns=t,ready_ns=r['done'],age_ns=r['done']-t,
                conversion_ns=d,skew_ns=skew,gap_ns=gap,strict_links=all(x['strict'] for x in pair),
                invalid=sorted(set(flags)),alarm=any(v['alarm'] for v in full),
                people_risk=any(v['near'] or v['uncertain'] for v in full),early=hints,
                received_ns=max(r['due']),views=header,region=region(pair)))
        prev=r['done']
    return out


def read_events(folder):
    with (folder/'faults.csv').open(encoding='utf-8-sig') as fp:
        return [(int(x['at_ns']),x['kind']) for x in csv.DictReader(fp)]


def run(folder,prefix):
    frames=jsonl(folder/'frames.jsonl')
    n=1200 if prefix=='smoke' else 5301
    with (folder/'gpu.jsonl').open() as fp:raw=list(map(json.loads,islice(fp,n)))
    require([r['seq'] for r in raw]==list(range(n)),'incomplete replay')
    terminal=min(t for t,k in read_events(folder) if k.endswith('_terminal'))
    rows=aligned(raw,frames,terminal)
    if prefix=='full':require(rows[:1200]==jsonl(folder/'smoke.jsonl'),'prefix differs')
    lines(folder/(prefix+'.jsonl'),rows)
    print(prefix,n,rows[0]['ready_ns'],rows[-1]['ready_ns'],'alarms',sum(r['alarm'] for r in rows),
           'invalid',sum(bool(r['invalid']) for r in rows),'bad links',sum(not r['strict_links'] for r in rows))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
