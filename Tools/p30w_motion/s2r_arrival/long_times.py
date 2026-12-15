"""Recover causal frame/telemetry associations from the C capture. No status promotion."""
from collections import Counter
from pathlib import Path
import gzip,json,math,sys
import numpy as np
from s2r_jointloop import camera_clock as clock,camera_release as release
from s2r_rgb.inputs import lines,jsonl,write
from .long_source import SIZE,MS,CAMS,require,SOURCE,digest,gather,longest,admitted
from . import long_source
from s2r_transfer import sessions

def normalize(pairs,gpu):
    """Only change indices for the zero-based array lookup in camera_release.aligned."""
    require(len(gpu)==len(pairs)>0,'capture count')
    n=pairs[0][0]['sequence']
    seen=set()
    last=0
    for i,(pair,g) in enumerate(zip(pairs,gpu,strict=True)):
        require(g['seq']==i+n==pair[0]['sequence'] and len(pair)==len(g['views'])==2
            and g['shift']==gpu[0]['shift'] and admitted(*pair),'ordering')
        require(g['due']==[a['host_rx_mono_ns'] for a in pair] and g['infer']>last,'timestamp')
        release.check_arrivals(g['due'],g['arr'],g['begin'],g['end'],g['infer'],g['first'],g['complete'],g['done'])
        for name,v,r in zip(CAMS,g['views'],pair,strict=True):
            require(v['camera']==r['camera']==name and v['sha256']==r['sha256']
                and v['sha256'] not in seen and (not v['first']['alarm'] or v['full']['alarm']),'mismatch')
            seen.add(v['sha256'])
        last=g['done']
    return [dict(g,seq=i) for i,g in enumerate(gpu)]

def telemetry():
    session=SOURCE/'session.json'
    require(digest(session)==sessions.SOURCES['C'][2][0] and sessions.match('C',json.loads(session.read_text()))
        and digest(sessions.URDF)==sessions.SHA,'C device and model')
    data={k:([],[],[],[]) for k in clock.LIMITS}
    hashes={'session.json':digest(session)}
    errors=[]
    hb=last=since=None
    for idx in range(57,92):
        f=SOURCE/('raw/%06d.jsonl.gz'%idx)
        sha=digest(f)
        if idx in sessions.SOURCES['C'][2]:require(sha==sessions.SOURCES['C'][2][idx],'previous digest')
        hashes[str(f.relative_to(SOURCE))]=sha
        with gzip.open(f) as fp:
            for line,b in enumerate(fp,1):
                kind=clock.TOPICS.get(b.split(b',',3)[2][1:-1])
                if not kind:continue
                _,rx,topic,raw=json.loads(b)
                t,v=sessions.decode(kind,bytes.fromhex(raw))
                bs,hs,fs,ls=data[kind]
                require(not bs or (bs[-1]<t and hs[-1]<=rx),'clock reversal')
                bs.append(t);hs.append(rx);fs.append(idx);ls.append(line)
                bad=[]
                if kind=='imu':
                    if not all(map(math.isfinite,v)) or abs(math.hypot(*v[6:])-1)>.02:bad.append('imu_payload')
                    if v[:6]!=last:since=t
                    if t-since>=100*MS:bad.append('imu_frozen')
                    last=v[:6]
                elif kind=='target':
                    if not np.isfinite(v).all():bad.append('target_payload')
                    if not (np.all(v[:,6]==v[0,6]) and 0<=v[0,6]<200):bad.append('target_clock')
                    if hb is not None and (v[0,6]-hb)%200!=1:bad.append('target_step')
                    hb=v[0,6]
                elif not (np.isfinite(v).all() and np.all(v[:,5]==4096) and np.all(v[:,6]==0)):
                    bad.append('state_payload')
                for issue in bad:errors.append(dict(at_ns=rx,kind=issue,chunk=idx,line=line))
    return data,hashes,errors

def clocks(src,out):
    launched=json.loads((src/'launch.json').read_text())
    require(digest(src/'pairs.jsonl')==launched['pairs'] and digest(src.parent/'plan.md')==launched['plan']
        and digest(Path(long_source.__file__))==launched['code']
        and digest(Path(long_source.camera.__file__))==launched['replay'],'input')
    pairs,meta=gather()
    records=jsonl(src/'pairs.jsonl')
    require(json.loads(json.dumps(meta))==launched['inputs'] and [list(v) for v in pairs]==records,'source mismatch')
    data,hashes,errors=telemetry()
    table=[]
    for i,pair in enumerate(pairs):
        for f in pair:
            t=clock.calibrate(dict(f,dequeue_ns=f['board_dequeue_mono_ns']-f['v4l2_mono_ns'],
                delta_ns=f['clock_uncertainty_ns'],faults=[]),data)
            table.append(dict(t,seq=i,source_seq=f['sequence'],sha256=f['sha256']))
    t0=min(r['stamp_ns'] for r in table)
    t1=max(r['host_ns'] for r in table)
    require(all(st[1][0]<t0-2_000*MS and st[1][-1]>t1+MS for st in data.values()),'telemetry coverage')
    events=sorted([v for v in errors if t0<=v['at_ns']<=t1]+[v for k,s in data.items()
        for v in clock.timeouts(s,k,t0) if t0<=v['at_ns']<=t1],key=lambda x:x['at_ns'])
    strict=[(a['epoch'],a['sequence']) for i,(a,b) in enumerate(pairs) if all(t['strict'] for t in table[2*i:2*i+2])]
    summary=dict(source=meta['source'],launch=digest(src/'launch.json'),pairs=digest(src/'pairs.jsonl'),
        session=sessions.SOURCES['C'][1],urdf=sessions.SHA,hashes=hashes,
        first_ns=t0,last_ns=t1,terminal=min(st[1][-1] for st in data.values())+20*MS+1,
        streams={k:sum(t0<=h<=t1 for h in s[1]) for k,s in data.items()},
        faults=Counter(e['kind'] for e in events),invalid=Counter(k for f in table for k in f['invalid']),
        strict_frames=sum(t['strict'] for t in table),strict_pairs=len(strict),longest_strict=longest(strict),
        camera_duration_s=[(pairs[-1][i]['board_ns']-pairs[0][i]['board_ns'])/1e9 for i in range(2)],
        largest_skew_ns=max(abs(a['board_ns']-b['board_ns'])+a['clock_uncertainty_ns']+b['clock_uncertainty_ns'] for a,b in pairs),
        gaps_max_ns=[max(b[i]['board_ns']-a[i]['board_ns'] for a,b in zip(pairs,pairs[1:])) for i in range(2)])
    out.mkdir()
    lines(out/'frames.jsonl',table);lines(out/'errors.jsonl',events)
    summary.update(frames=digest(out/'frames.jsonl'),events=digest(out/'errors.jsonl'))
    write(out/'timing.json',summary)
    print({k:v for k,v in summary.items() if k!='hashes'})

def release_rows(src,times):
    info=json.loads((times/'timing.json').read_text())
    require(digest(src/'launch.json')==info['launch'] and digest(src/'pairs.jsonl')==info['pairs']
        and digest(times/'frames.jsonl')==info['frames'] and digest(times/'errors.jsonl')==info['events'],'clock records')
    pairs=jsonl(src/'pairs.jsonl')
    gpu=jsonl(src/'gpu.jsonl')
    require(len(pairs)==SIZE,'length')
    frames=jsonl(times/'frames.jsonl')
    normalized=normalize(pairs,gpu)
    output=release.aligned(normalized,frames,info['terminal'])
    for i,(r,g) in enumerate(zip(output,gpu,strict=True)):
        require(r['seq']==i and r['stamp_ns']<=r['received_ns']<=r['ready_ns'] and r['skew_ns']<=10*MS
            and r['age_ns']==r['ready_ns']-r['stamp_ns'] and r['received_ns']==max(g['due']),'clock')
        r.update(source_seq=g['seq'],region='C')
    return output

def dispatch(src,times,out):
    data=release_rows(src,times)
    out.mkdir()
    lines(out/'full.jsonl',data)
    stats=dict(gpu=digest(src/'gpu.jsonl'),timing=digest(times/'timing.json'),rows=digest(out/'full.jsonl'),
        count=len(data),strict_pairs=sum(v['strict_links'] for v in data),alarms=sum(v['alarm'] for v in data),
        invalid_pairs=sum(bool(v['invalid']) for v in data),invalid=Counter(k for v in data for k in v['invalid']),
        people_risk=sum(v['people_risk'] for v in data))
    for key,values in [('age',[(v['age_ns']+v['conversion_ns'])/MS for v in data]),
                       ('service',[(v['ready_ns']-v['received_ns'])/MS for v in data])]:
        stats[key+'_ms']=dict(zip(('min','p50','p95','p99','max'),map(float,np.percentile(values,[0,50,95,99,100]))))
    write(out/'summary.json',stats)
    print(stats)

if __name__=='__main__':{'clocks':clocks,'release':dispatch}[sys.argv[1]](*map(Path,sys.argv[2:]))
