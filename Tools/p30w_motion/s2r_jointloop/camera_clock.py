"""Recover board and host clocks directly from the mother capture. No substitution or interpolation."""
import bisect,gzip,json,sys,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
from s2r_rgb import fresh as f
from s2r_rgb.inputs import MS,require,write,jsonl,lines
from s2r_recheck.rgb_clocks import associate,TOPICS,LIMITS
from s2r_recheck.rgb_report import csv_write
from s2r_transfer import sessions
from .camera_run import batches


def anchor(stamps,hosts,t,received):
    """Upper bound from the best same-host observation available at or before this board time."""
    i=associate(stamps,hosts,t,received)
    first=bisect.bisect_left(stamps,t-2000*MS)
    if i<first:return None,i
    return t+min(hosts[j]-stamps[j] for j in range(first,i+1)),i


def timeouts(stream,kind,start):
    ts,h,c,l=stream
    out=[]
    for i in range(1,len(h)):
        for a,gap,cap,at in [('rx',h[i]-h[i-1],20*MS,h[i-1]+20*MS+1),
                            ('board',ts[i]-ts[i-1],LIMITS[kind],h[i])]:
            if gap>cap and at>=start:
                out.append(dict(at_ns=at,kind=kind+'_'+a,gap_ns=gap,cap_ns=cap,
                       prev_host_ns=h[i-1],host_ns=h[i],chunk=c[i],line=l[i]))
    out.append(dict(at_ns=h[-1]+20*MS+1,kind=kind+'_terminal',gap_ns=None,cap_ns=20*MS,
                    prev_host_ns=h[-1],host_ns=None,chunk=c[-1],line=l[-1]))
    return out


def packets():
    session=f.SOURCE/'session.json'
    require(f.digest(session)==sessions.SOURCES['D'][2][0] and sessions.match('D27',f.read(session))
            and f.digest(sessions.URDF)==sessions.SHA,'device or URDF changed')
    spec={n:v for v,n in [s.split('  ',1) for s in (f.RAW/'原始文件.sha256').read_text().splitlines()]}
    data={k:([],[],[],[]) for k in LIMITS}
    hashes={}
    faults=[];counts=Counter()
    last_imu=heartbeat=None
    longest=0
    for c in range(1,28):
        key=f'./raw/{c:06d}.jsonl.gz'
        p=f.SOURCE/key
        require(f.digest(p)==spec[key],'telemetry fingerprint')
        hashes[key]=spec[key]
        with gzip.open(p) as stream:
            for l,raw in enumerate(stream,1):
                _,h,topic,wire=raw.split(b',',3)
                kind=TOPICS.get(topic[1:-1])
                if not kind:continue
                _,host,_,encoded=json.loads(raw)
                t,v=sessions.decode(kind,bytes.fromhex(encoded))
                ts,hs,cs,ls=data[kind]
                require(not ts or (ts[-1]<t and hs[-1]<=host),'clock reversal')
                ts.append(t);hs.append(host);cs.append(c);ls.append(l)
                issues=[]
                if kind=='imu':
                    if not all(map(math.isfinite,v)) or abs(math.hypot(*v[6:])-1)>.02:issues.append('imu_payload')
                    if v[:6]!=last_imu:since=t
                    longest=max(longest,t-since)
                    if t-since>=100*MS:issues.append('imu_frozen')
                    last_imu=v[:6]
                elif kind=='target':
                    if not np.isfinite(v).all():issues.append('target_payload')
                    if not (np.all(v[:,6]==v[0,6]) and 0<=v[0,6]<200):issues.append('target_clock')
                    if heartbeat is not None and (v[0,6]-heartbeat)%200!=1:issues.append('target_step')
                    heartbeat=v[0,6]
                else:
                    if not (np.isfinite(v).all() and np.all(v[:,5]==4096) and np.all(v[:,6]==0)):
                        issues.append('state_payload')
                for code in issues:
                    counts[code]+=1
                    faults.append(dict(at_ns=host,kind=code,gap_ns=None,cap_ns=None,
                             prev_host_ns=hs[-2] if len(hs)>1 else None,host_ns=host,chunk=c,line=l))
    return data,faults,dict(hashes=hashes,issues=counts,same_imu_ns=longest,
              streams={k:dict(count=len(v[0]),first=v[1][0],last=v[1][-1]) for k,v in data.items()})


def calibrate(frame,data):
    t=frame['board_ns'];rx=frame['host_rx_mono_ns']
    refs={};best={}
    for kind,limit in LIMITS.items():
        ts,hs,cs,ls=data[kind]
        x,i=anchor(ts,hs,t,rx)
        if x is not None:best[kind]=x
        if i<1:
            refs[kind]=dict(status='absent')
            continue
        refs[kind]=dict(status='ok' if t-ts[i]<=limit else 'age',stamp_ns=ts[i],host_ns=hs[i],
            age_ns=t-ts[i],chunk=cs[i],line=ls[i],previous_board_gap_ns=ts[i]-ts[i-1],
            previous_host_gap_ns=hs[i]-hs[i-1])
    cap=rx-frame['dequeue_ns']
    imu=min(cap,best['imu']) if 'imu' in best else None
    safe=min([cap,*best.values()])
    errors=list(frame['faults'])
    if imu is None or len(best)!=3:errors.append('clock_unknown')
    if frame['delta_ns']>MS:errors.append('clock_uncertainty')
    for k in LIMITS:
        if refs[k]['status']!='ok':errors.append(k+'_age')
    strict=all(r['status']=='ok' and 0<r['previous_board_gap_ns']<=LIMITS[k] and
                      0<r['previous_host_gap_ns']<=20*MS for k,r in refs.items())
    return dict(camera=frame['camera'],seq=frame['sequence'],segment=frame['segment'],idx=frame['idx'],
             board_ns=t,host_ns=rx,v4l2_ns=frame['v4l2_mono_ns'],dequeue_ns=frame['dequeue_ns'],
             uncertainty_ns=frame['delta_ns'],stamp_ns=safe,imu_est_ns=imu,anchors=best,
             strict=strict,refs=refs,invalid=errors)


def run(out):
    pairs,_=batches()
    data,bad,info=packets()
    summary=info['streams']
    print('telemetry',summary,'faults',info['issues'],'max static ns',info['same_imu_ns'],flush=True)
    records=[]
    for pair in pairs:
        for f0 in pair:
            row=calibrate(f0,data)
            with (f.SOURCE/'同步影像'/f0['camera']/('%07d.mjpg'%f0['segment'])).open('rb') as fp:
                fp.seek(f0['offset_bytes'])
                row['sha256']=hashlib.sha256(fp.read(f0['length_bytes'])).hexdigest()
            records.append(row)
    t0=min(r['stamp_ns'] for r in records)
    events=sorted([e for e in bad if e['at_ns']>=t0]+
         [e for k,s in data.items() for e in timeouts(s,k,t0)],key=lambda x:x['at_ns'])
    require(len(records)==10602 and t0>max(x['first'] for x in summary.values()),'coverage')
    ref=jsonl(out.parent/'交付复核01/current_clocks.jsonl')
    section=records[2*4473:2*5049]
    for r,y in zip(section,ref,strict=True):
        require(r['sha256']==y['sha256'] and r['imu_est_ns']==y['raw_estimate_ns']
            and all(y['refs'][k]==r['refs'][k] for k in LIMITS),'reference change')
    info.update(device=sessions.DEVICE,urdf=sessions.SHA,session=sessions.SOURCES['D'][2][0],
       faults=Counter(e['kind'] for e in events),invalid=Counter(q for v in records for q in v['invalid']),
       strict_frames=sum(r['strict'] for r in records),first_ns=t0,version=f.digest(Path(__file__)))
    lines(out/'frames.jsonl',records)
    csv_write(out/'faults.csv',events)
    write(out/'timing.json',info)
    print('computed',len(records),info['faults'],info['invalid'],info['strict_frames'])


if __name__=='__main__':run(Path(sys.argv[1]))
