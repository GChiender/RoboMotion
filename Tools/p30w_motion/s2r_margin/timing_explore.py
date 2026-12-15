"""Post-hoc variants. Preserve all cases including conflicting intent and misses."""
from .timing_intent import IntentGate
from .timing_source import (PLAN,VIS,read_verified,truth,designs,inject,offline,require,
                            table,np,dump,M,f,Path,json,files)
from .timing_run import REASONS
from concurrent.futures import ProcessPoolExecutor
from heapq import merge

MODES=('strict_intent','parallel_intent')
CODES=REASONS+['missing_yaw','active_yaw']


def inputs(data,spec):
    _,cmd,images,t0,t1=data
    kind,k,seq,base=spec
    muted=kind.startswith('mute_')
    kind=kind.removeprefix('mute_').removeprefix('drop_')
    imu,pairs=inject(data,(kind,k,seq,base))
    rise=next((h for h,w in cmd if base-200*M<=h<=base and abs(w)>.01),base)
    def commands():
        for h,yaw in cmd:
            if rise<=h<base+700*M:
                if spec[0].startswith('drop_'):continue
                if muted:yaw=0.
            yield h,1,(yaw,)
    return list(merge(((h,0,(t,w)) for h,t,w in imu),
                      commands(),((h,2,(x.p,)) for h,x in pairs)))


def run(times,stream,parallel):
    g=IntentGate(parallel=parallel)
    send=(g.sample,g.command,g.pair)
    j=0
    out=[]
    for host in times:
        while j<len(stream) and stream[j][0]<=host:
            h,m,v=stream[j]
            send[m](h,*v)
            j+=1
        reason,pulse=g.check(host)
        out.append((CODES.index(reason),pulse))
    return np.asarray(out,np.uint8)


def score(case,method,mat,now,ref,intent,events):
    level=mat[:,0]==0
    pulse=mat[:,1]==1
    rows=[]
    for k,(a,b) in enumerate(events,1):
        for phase in range(20):
            idx=np.flatnonzero(pulse&(now>=a)&(now<b)&(ref==1))
            idx=idx[idx%20==phase]
            delay=(int(now[idx[0]])-a)/M if len(idx) else None
            rows.append(dict(case=case,method=method,anchor=k,phase=phase,delay_ms=delay))
    delays=[r['delay_ms'] for r in rows if r['delay_ms'] is not None]
    quant=np.percentile(delays,[0,50,95,100]).tolist() if delays else [None]*4
    result=dict(case=case,method=method,ticks=len(now),supported=int(level.sum()),
        false=int((level&(ref==0)).sum()),unknown=int((level&(ref<0)).sum()),
        yaw_cmd=int((level&(intent==1)).sum()),pulses=int(pulse.sum()),
        matched=len(delays),misses=len(rows)-len(delays),
        unmatched=int(pulse.sum())-len(delays),
        **dict(zip(('min','median','p95','max'),quant)))
    return result,rows


def job(payload):
    data,spec=payload
    kind,k,seq,base=spec
    case=f'{kind}_{k}'
    stream=inputs(data,spec)
    now,ref,intent,events=truth(data)
    matrices={};stats=[];delays=[]
    for mode in MODES:
        parallel=mode==MODES[1]
        mat=np.empty((len(now),2),np.uint8)
        for phase in range(20):
            mat[phase::20]=run(now[phase::20].tolist(),stream,parallel)
        cutoff=base+125*M if base else events[0][0]+200*M
        q=np.flatnonzero(now<=cutoff)[::20]
        prefix=run(now[q].tolist(),[p for p in stream if p[0]<=cutoff],parallel)
        require(np.array_equal(mat[q],prefix),'causality')
        matrices[mode+'_'+case]=mat
        s,l=score(case,mode,mat,now,ref,intent,events)
        stats.append(s);delays.extend(l)
    return matrices,stats,delays


def main(root=VIS/'双向预测01'):
    require(json.loads((root/'冻结.json').read_text())['files']==files(),'base drift')
    hashes={p.name:f.digest(p) for p in [Path(__file__),Path(__file__).with_name('timing_intent.py'),
                                              PLAN.with_name('plan_intent.md')]}
    for batch in ('D1','D2'):
        data=read_verified(batch)
        now,ref,intent,events=truth(data)
        jobs=designs(data)
        for k,(a,b) in enumerate(events,1):
            if b!=data[-1]:
                for key in ('drop_common_fresh','mute_restart12','mute_replay_imu','mute_common_fresh'):
                    jobs.append((key,k,0,b))
        stats=[];delay=[]
        archive=dict(host=now,reference=ref,intention=intent)
        with ProcessPoolExecutor(max_workers=3) as pool:
            for matrices,s,l in pool.map(job,[(data,spec) for spec in jobs]):
                stats.extend(s);delay.extend(l);archive.update(matrices)
        out=root/batch/'探索'
        out.mkdir()
        table(out/'汇总.csv',stats)
        table(out/'事件.csv',delay)
        np.savez_compressed(out/'各拍.npz',**archive)
        print(batch,stats[:2])
    dump(root/'探索.json',dict(files=hashes,codes=CODES,columns=['reason','event']))


if __name__=='__main__':
    offline()
    main()
