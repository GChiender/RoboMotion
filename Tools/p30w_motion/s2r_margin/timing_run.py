"""Host-side replay with 20 disjoint scheduler phases, same original motion."""
from concurrent.futures import ProcessPoolExecutor
from .timing_source import (VIS,INPUT_SHA,files,read_verified,truth,designs,inject,offline,
                            dump,require,table,np,sys,json,M,f)
from .timing import Gate
from s2r_contactfit.vision_gate import evidence

REASONS='quiet start warmup imu_missing imu_silent imu_pending imu_behind imu_sequence imu_invalid image_old image_silent image_motion turning overlap repeat desync invalid short disagree sequence'.split()
METHODS=('image','cached','gate')
COLUMNS=['reason']+[m+q for m in METHODS for q in ('_status','_event')]


def prepare(data,spec):
    packets,pairs=inject(data,spec)
    h,t,w=map(np.array,zip(*packets))
    observations=[]
    for ready,x in pairs:
        cached=x.low and evidence(t,h,w,x.rx())=='quiet'
        observations.append((ready,x,cached))
    return packets,observations


def run(now,packets,pairs):
    gate=Gate()
    i=j=0
    image=cached=False
    records=[]
    for poll in now:
        shot=snapshot=False
        while True:
            h=packets[i][0] if i<len(packets) else poll+1
            r=pairs[j][0] if j<len(pairs) else poll+1
            if min(h,r)>poll:break
            if h<=r:
                gate.sample(*packets[i])
                i+=1
            else:
                ready,x,cached=pairs[j]
                gate.pair(ready,x.p)
                image=x.low
                shot|=x.held
                snapshot|=x.held and cached
                j+=1
        why,pulse=gate.check(poll)
        records.append((REASONS.index(why),image,shot,cached,snapshot,why=='quiet',pulse))
    return np.array(records,dtype=np.uint8)


def score(times,reference,intent,events,mat,phase):
    scores=[];latency=[]
    for mi,method in enumerate(METHODS):
        level=mat[:,1+2*mi].astype(bool)
        spikes=np.flatnonzero(mat[:,2+2*mi])
        good=spikes[reference[spikes]==1]
        matched=0
        for k,(start,end) in enumerate(events,1):
            idx=good[(times[good]>=start)&(times[good]<end)]
            matched+=bool(len(idx))
            delay=(int(times[idx[0]])-start)/M if len(idx) else None
            latency.append(dict(method=method,phase=phase,anchor=k,start=start,end=end,delay_ms=delay))
        scores.append(dict(method=method,phase=phase,ticks=len(times),supported=int(level.sum()),
            false=int((level&(reference==0)).sum()),unknown=int((level&(reference<0)).sum()),
            yaw_cmd=int((level&(intent==1)).sum()),pulses=len(spikes),matched=matched,
            misses=len(events)-matched,unmatched=len(spikes)-matched))
    return scores,latency


def job(payload):
    data,spec=payload
    kind,k,seq,base=spec
    now,ref,intent,events=truth(data)
    packets,pairs=prepare(data,spec)
    mat=np.empty((len(now),len(COLUMNS)),np.uint8)
    scores=[];latencies=[]
    for phase in range(20):
        sl=slice(phase,None,20)
        mat[sl]=run(now[sl].tolist(),packets,pairs)
        s,l=score(now[sl],ref[sl],intent[sl],events,mat[sl],phase)
        scores.extend(s);latencies.extend(l)
    # Exact truncated replay at an evaluation-only cutoff. Nothing after it is delivered.
    cutoff=base+75*M if base else events[0][0]+250*M
    q=np.flatnonzero(now<=cutoff)[::20]
    prefix=run(now[q].tolist(),[p for p in packets if p[0]<=cutoff],[p for p in pairs if p[0]<=cutoff])
    require(np.array_equal(mat[q],prefix),'prefix')
    key=f'{kind}_{k}'
    stats=[]
    for method in METHODS:
        rows=[r for r in scores if r['method']==method]
        delays=[r['delay_ms'] for r in latencies if r['method']==method and r['delay_ms'] is not None]
        quant=np.percentile(delays,[0,50,95,100]).tolist() if delays else [None]*4
        stats.append(dict(case=key,method=method,seq=seq,base=base,prefix_ns=cutoff,
            **{z:sum(r[z] for r in rows) for z in rows[0] if z not in ('phase','method')},
            **dict(zip(('min','median','p95','max'),quant))))
    return key,mat,scores,latencies,stats


def main(batch,root=VIS/'双向预测01'):
    current=dict(inputs=INPUT_SHA,telemetry=f.NPZ,files=files(),codes=REASONS,columns=COLUMNS)
    lock=root/'冻结.json'
    if batch=='D2':require(current==json.loads(lock.read_text()),'changed after development')
    data=read_verified(batch)
    now,ref,intent,events=truth(data)
    matrices=dict(host=now,reference=ref,intention=intent)
    summary=[];scores=[];delays=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key,mat,s,l,stats in pool.map(job,[(data,spec) for spec in designs(data)]):
            matrices[key]=mat
            summary+=stats
            scores.extend(dict(case=key,**r) for r in s)
            delays.extend(dict(case=key,**r) for r in l)
    require(current['files']==files(),'changed during run')
    out=root/batch
    out.mkdir()
    table(out/'汇总.csv',summary)
    table(out/'相位.csv',scores)
    table(out/'事件.csv',delays)
    np.savez_compressed(out/'各拍.npz',**matrices)
    if batch=='D1':dump(lock,current)
    for row in summary[:3]:print(row)


if __name__=='__main__':
    offline()
    main(sys.argv[1])
