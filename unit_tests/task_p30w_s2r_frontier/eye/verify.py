"""Rebuild all phase counters from decision arrays and direct raw side-channel samples."""
from pathlib import Path
import sys,json
import numpy as np
from s2r_frontier.eye_run import (provenance,read_verified,truth,cases,table,BASE,
                                   require,f,M,MODES,PRIOR,offline,ts)
from s2r_frontier.eye_stream import MUTE


def sensors(grid,source,kind,base):
    valid=np.ones(len(grid),bool)
    for field,label,limit,age in [('gamepad','pad',.01,80),('target','target',0.,20),('state','state',.15,20)]:
        stamp=source[field+'_host_mono_ns']
        ix=stamp.searchsorted(grid,'right')-1
        require(ix.min()>=0,'missing side reference')
        t=stamp[ix]
        v=source[field][ix]
        y=abs(v[:,2]) if field=='gamepad' else np.max(abs(v[:,3::4,1]),axis=1)
        if label in MUTE.get(kind,()):
            y[(t>=base-200*M)&(t<base+700*M)]=0
        valid&=(grid-t<=age*M)&(y<=limit)
    return valid


def summary(batch,k,name,methods):
    exact=[z for z in methods if z['batch']==batch and z['method']==name and (k==0 or k==z['anchor'])]
    require(len(exact)==12*(1 if k else (1 if batch=='D1' else 2)),'target count')
    delays=[x for r in exact for x in r['delays']]
    quant=np.percentile(delays,[0,50,95,100]) if delays else [None]*4
    return dict(batch=batch,anchor=k,method=name,events=len(exact)*20,found=len(delays),
                missed=len(exact)*20-len(delays),early=sum(r['early'] for r in exact),
                late=sum(r['late'] for r in exact),within_150=sum(d<=150 for d in delays),
                within_300=sum(d<=300 for d in delays),
                **{x:sum(r[x] for r in exact) for x in ['unmatched','false','unknown','yaw_cmd']},
                **dict(zip(('min_ms','median_ms','p95_ms','max_ms'),quant)))


def audit(root):
    source=np.load(f.RAW/'主操作段_原频率.npz')
    require(json.loads((root/'冻结.json').read_text())==provenance(),'fingerprints')
    total=0
    groups=[];extra=[];none=[];summary_rows=[]
    for batch in ('D1','D2'):
        data=read_verified(batch);grid,ref,cmd,events=truth(data)
        folder=root/batch
        raw=np.load(folder/'各拍.npz',allow_pickle=False)
        for k,v in zip(('host','reference','intention'),(grid,ref,cmd)):
            np.testing.assert_array_equal(raw[k],v)
        details=ts.read(folder/'事件.csv')
        records=ts.read(folder/'汇总.csv')
        cases_here=list(cases(data))
        keys={(r['case'],r['method']):r for r in records}
        delay={(r['case'],r['method'],int(r['anchor']),int(r['phase'])):r['delay_ms'] for r in details}
        require(len(raw.files)-3==len(records)==len(keys)==len(cases_here)*5,'matrix count')
        require(len(delay)==len(details)==len(records)*20*len(events),'event count')
        for category,(kind,k,seq,base) in cases_here:
            case=f'{kind}_{k}'
            valid=sensors(grid,source,kind,base)
            for method in (BASE,*MODES):
                r=keys[case,method]
                require((r['group'],int(r['affected']),int(r['seq']),int(r['base']))==(category,k,seq,base),'key')
                arr=raw[method+'_'+case]
                require(arr.shape==(len(grid),2) and arr[:,1].max()<=1,'shape')
                level=arr[:,0]==0; pulse=arr[:,1]==1
                require(not (pulse&~level).any(),'spurious event')
                if method in ('guard','watch'):
                    require(not (level&~valid).any(),'invalid side channels')
                if method=='guard':
                    np.testing.assert_array_equal(level,valid&(raw['rejoin_'+case][:,0]==0))
                counters=dict(ticks=len(level),supported=level.sum(),pulses=pulse.sum(),
                              false=np.sum(level&(ref==0)),unknown=np.sum(level&(ref<0)),
                              yaw_cmd=np.sum(level&(cmd==1)))
                all_delays=[]
                hit={}
                for j,(a,b) in enumerate(events,1):
                    good=pulse&(ref==1)&(grid>=a)&(grid<b)
                    hit[j]=[]
                    for phase in range(20):
                        ii=np.flatnonzero(good[phase::20])
                        idx=phase+20*int(ii[0]) if len(ii) else None
                        expected=delay[case,method,j,phase]
                        if idx is not None:
                            dt=(int(grid[idx])-a)/M
                            require(expected==str(dt),'delay')
                            hit[j].append(dt)
                            all_delays.append(dt)
                        else:require(not expected,'unmatched')
                counters.update(matched=len(all_delays),misses=len(events)*20-len(all_delays),
                                unmatched=counters['pulses']-len(all_delays))
                for field,value in counters.items():require(value==int(r[field]),field)
                row=dict(batch=batch,method=method,case=case,anchor=k,**counters)
                if category=='target':
                    # Count early detections in an IMU gap before missing packets were observable.
                    a,b=events[k-1];dist=hit[k]
                    if kind.startswith('gap') or kind=='queue80':
                        limit=base+(75 if kind=='queue80' else int(kind[3:])-2)*M
                        early=sum(dt<(limit-a)/M for dt in dist)
                    else:early=0
                    groups.append(dict(**row,found=len(dist),missed=20-len(dist),early=early,
                                       late=len(dist)-early,delays=dist))
                if category=='clean':
                    for j,(a,b) in enumerate(events,1):
                        z=hit[j]
                        none.append(dict(batch=batch,anchor=j,method=method,start=a,end=b,
                                     span_ms=(b-a)/M,matched=len(z),min_ms=min(z) if z else None,
                                     max_ms=max(z) if z else None,
                                     false=counters['false'],unmatched=counters['unmatched']))
                if category=='resume':
                    gaps=level&(ref==0)
                    first=grid[gaps]
                    per_phase=[int(gaps[j::20].sum()) for j in range(20)]
                    extra.append(dict(**row,first_ms=(int(first[0])-base)/M if len(first) else None,
                        last_ms=(int(first[-1])-base)/M if len(first) else None,
                        affected_phases=sum(i>0 for i in per_phase),max_ticks_per_phase=max(per_phase)))
                total+=1
        paired=[];lost=0
        for (case,method,anchor,phase),v in delay.items():
            row=keys[case,method]
            if method!='watch' or row['group']!='target' or int(row['affected'])!=anchor:continue
            before=delay[case,BASE,anchor,phase]
            if v and not before:paired.append((anchor,float(v)))
            if before and not v:lost+=1
        require(lost==0 and len(paired)==(20 if batch=='D1' else 175),'paired gains')
        require(all(i==len(events) for i,x in paired),'gain outside final event')
        print(batch,'new hits',len(paired),'lost',lost,'150/300/total',sum(x<=150 for i,x in paired),
              sum(x<=300 for i,x in paired),len(paired))
        for method in (BASE,*MODES):
            for j in range(len(events)+1):
                summary_rows.append(summary(batch,j,method,groups))
    require(total==255,'total traces')
    for row in ts.read(PRIOR/'故障目标.csv'):
        if row['method']!=BASE:continue
        r=next(x for x in summary_rows if x['batch']==row['batch'] and x['method']==BASE and x['anchor']==0)
        require(all(r[key]==int(row[key]) for key in ('found','missed','unmatched')),'historical')
    for r in groups:
        z=r.pop('delays')
        r.update(min_ms=min(z) if z else None,max_ms=max(z) if z else None)
    return {'故障目标':summary_rows,'逐故障':groups,'换向':extra,'原流':none}


def verify(root):
    for name,rows in audit(root).items():
        p=root/(name+'.csv')
        if p.exists():
            expected=[{k:str(v) if v is not None else '' for k,v in r.items()} for r in rows]
            require(ts.read(p)==expected,name+' drift')
        else:table(p,rows)
        print('ok',name,len(rows))


if __name__=='__main__':
    offline()
    verify(Path(sys.argv[1]))
