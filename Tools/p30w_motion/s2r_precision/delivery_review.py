"""Compare local opportunities only. Never authorize movement, bypass a fault, or synthesize frames."""
import numpy as np
from bisect import bisect_left
from pathlib import Path
import sys,json
from s2r_async.clock_tools import write,read,dump,signed,lines,need,digest
from s2r_async.schedule import original,MANIFEST
from .delivery import CAP,MS,STEP,TTL,link,runs,margin,wait

def faults(arr,method):
    events=[]
    for k,values in arr.items():
        ts,h=values[:2]
        for mode,series,cap in [('rx',h,20*MS),('board',ts,CAP[k])]:
            for i in np.where(np.diff(series)>cap)[0]:
                events.append((int(h[i]+cap+1 if mode=='rx' else h[i+1]),k+'_'+mode,int(series[i+1]-series[i])))
        events.append((int(h[-1]+20*MS+1),k+'_terminal',None))
    return sorted(events)

def frame_rows(arr,frames,method):
    diffs={k:y[1]-y[0] for k,y in arr.items()}
    output=[]
    for f in frames:
        t=f['board_ns'];rx=f['host_ns']
        rec=dict(method=method,camera=f['camera'],seq=f['seq'],board=t,host=rx,pts_ns=f['v4l2_ns'],
                 segment=f['segment'],idx=f['idx'],sha256=f['sha256'])
        q=rx-f['dequeue_ns']
        for k,(ts,h,side,sh,ln) in arr.items():
            i,ok=link((ts,h),t,rx,CAP[k])
            a=bisect_left(ts,t-2_000*MS)
            need(i>=a,'anchor absent')
            q=min(q,int(t+diffs[k][a:i+1].min()))
            if method=='parent':
                ref=f['refs'][k]
                need((ts[i],h[i],sh[i],ln[i])==(ref['stamp_ns'],ref['host_ns'],ref['chunk'],ref['line']),'link')
        if method=='parent':need(q==f['stamp_ns'],'old stamp')
        rec.update(stamp=q,dq=q+f['dequeue_ns'],delta=q-f['stamp_ns'])
        def available(delay):
            return all(link((s[0],s[1]),t,q+delay*MS,CAP[k])[1] for k,s in arr.items())
        delay,ok=wait(27,35,available)
        rec.update(wait_ms=delay,wait_valid=int(ok),fixed27_valid=int(available(27)))
        profiles=[('rx',rx),('early',q+30*MS),('dq',rec['dq']),('adaptive',q+delay*MS),('fixed27',q+27*MS)]
        for profile,when in profiles:
            strict=True;anchors=[]
            for k,(ts,h,side,sh,ln) in arr.items():
                i,ok=link((ts,h),t,when,CAP[k])
                a=bisect_left(ts,t-2_000*MS)
                need(i>=a,'missing clock anchor')
                anchors.append(int(t+diffs[k][a:i+1].min()))
                if profile in ('early','adaptive'):
                    rec[profile+'_'+k+'_ok']=int(ok)
                    rec[profile+'_'+k+'_age']=int(t-ts[i])
                    rec[profile+'_'+k+'_rx']=int(h[i])
                if profile=='rx':
                    rec.update({k+'_direct':int(side[i]),k+'_chunk':int(sh[i]),k+'_line':int(ln[i]),
                           k+'_age':int(t-ts[i]),k+'_recv':int(h[i])})
                strict&=bool(ok)
            need(min(anchors)==q,'future clock anchor')
            rec[profile+'_valid']=int(strict)
        if method=='parent':need(rec['rx_valid']==f['strict'],'old strict')
        output.append(rec)
    return output

def opportunities(rows,frames,events,method):
    stamp=[];guard=[];clean=[];flags=[]
    for i,r in enumerate(rows):
        pair=frames[2*i:2*i+2]
        need(all(x['seq']==i and x['sha256']==v['sha256'] for x,v in zip(pair,r['views'],strict=True)),'image binding')
        stamp.append(min(f['stamp'] for f in pair));guard.append(r['conversion_ns'])
        flags.append(not (r['alarm'] or r['people_risk'] or r['early']))
        clean.append(not (set(r['invalid'])-{'age','telemetry_ended','gap','imu_age','state_age','target_age'}))
    stamp=np.array(stamp);guard=np.array(guard)
    times=np.array([t for t,_,_ in events])
    pairs=[];results=[];phase_rows=[]
    for mode in ('actual','rx_zero','dq_zero','each30','each30_80','each27_80','join_80'):
        ready=[];links=[];prev=0
        for i,r in enumerate(rows):
            pair=frames[2*i:2*i+2]
            if mode=='actual':now=r['ready_ns'];check='rx'
            elif mode=='rx_zero':now=r['received_ns'];check='rx'
            elif mode=='dq_zero':now=max(f['dq'] for f in pair);check='dq'
            else:
                check='adaptive' if mode=='join_80' else ('fixed27' if mode=='each27_80' else 'early')
                begin=max(f['stamp']+MS*(f['wait_ms'] if check=='adaptive' else 27 if check=='fixed27' else 30) for f in pair)
                pc=80 if mode.endswith('_80') else 100
                now=max(begin,prev)+((r['ready_ns']-r['received_ns'])*pc+99)//100
            prev=now;ready.append(now)
            links.append(all(f[check+'_valid'] for f in pair))
        ready=np.array(ready);need(np.all(np.diff(ready)>0),'delivery order')
        consecutive=np.r_[True,np.diff(ready)<=TTL]
        slack=margin(stamp[:-1],guard[:-1],ready[1:])
        first_fault=np.searchsorted(times,stamp-guard)
        deadline=stamp+TTL-guard
        # All phases. Reserve to next actual tick plus the following whole period on the current pair.
        ok=(ready+2*STEP<=deadline)&np.array(links)&np.array(clean)&consecutive
        clear=ok & np.array(flags)
        gapfree=(np.searchsorted(times,ready+2*STEP,side='right')==first_fault)&(ready+2*STEP<times[-3])
        for q,(valid,across) in {'timing':(ok,slack>=0),'links':(ok&gapfree,(slack>=0)&(np.diff(first_fault)==0)),
                     'quiet':(clear&gapfree,(slack>=0)&(np.diff(first_fault)==0))}.items():
            segments=runs(valid,across)
            a,b=max(segments,key=lambda p:ready[p[1]]-ready[p[0]],default=(0,0))
            n=max((y+1-x for x,y in segments),default=0)
            results.append(dict(method=method,mode=mode,kind=q,eligible=int(valid.sum()),
                eligible_links=int(np.sum(across & valid[:-1] & valid[1:])),margin_pass=int((slack>=0).sum()),
                nominal=int((slack>=-STEP).sum()),groups3=sum(y-x>=2 for x,y in segments),
                groups60=sum(ready[y]-ready[x]>=60000*MS for x,y in segments),max_pairs=n,
                longest_a=a if n else None,longest_b=b if n else None,
                span_ms=float(ready[b]-ready[a])/MS if n else None))
        for phase in range(20):
            origin=rows[0]['ready_ns']+phase*MS
            tick=ready+((origin-ready)%STEP)
            clear_tick=(tick+STEP<=deadline)&np.array(links)&np.array(clean)&np.array(flags)&consecutive
            valid_tick=clear_tick & (np.searchsorted(times,tick+STEP,side='right')==first_fault)&(tick+STEP<times[-3])
            pieces=runs(valid_tick,(tick[1:]<=deadline[:-1])&(np.diff(first_fault)==0))
            eligible=[(x,y) for x,y in pieces if y>=x+2]
            a,b=max(eligible,key=lambda p:tick[p[1]]-tick[p[0]],default=(0,0))
            phase_rows.append(dict(method=method,mode=mode,phase=phase,groups3=len(eligible),
                start=a if eligible else None,end=b if eligible else None,
                span_ms=int((tick[b]-tick[a])//MS),after_third_ms=int((tick[b]-tick[a+2])//MS) if eligible else 0))
        for i,r in enumerate(rows):
            pairs.append(dict(method=method,mode=mode,seq=i,stamp_ns=stamp[i],age_margin_ns=guard[i],
                 ready_ns=ready[i],next_slack_ns=slack[i] if i<len(slack) else None,local=int(ok[i]),
                 no_fault=int(gapfree[i]),quiet=int(flags[i]),link=int(links[i]),region=r['region']))
    return results,pairs,phase_rows

def main(vision,out):
    cam=vision/'本台图像时序01'
    rows=original(cam);frames=lines(signed(cam,'frames.jsonl'))
    need(digest(out/'arrivals.npz')==json.loads((out/'source.json').read_text())['arrivals'],'arrivals')
    z=np.load(out/'arrivals.npz')
    all_events=[];ref=[];summary=[];pieces=[];phases=[];common=[]
    begin=max(int(z['direct_'+k][0,1]) for k in CAP)+20*MS
    end=min(int(z['parent_'+k][-1,1]) for k in CAP)
    for method in ['parent','first','direct']:
        arr={k:z[method+'_'+k].T for k in CAP}
        if method=='first':
            # Do not diagnose past the old stop using the only receiver still online.
            for k in CAP:
                size=len(z['parent_'+k])
                arr[k]=arr[k][:,:size]
                need(np.array_equal(arr[k][0],z['parent_'+k][:,0]),'new board times')
        events=faults(arr,method)
        if method=='parent':
            prev=read(signed(cam,'faults.csv'))
            need([(t,k) for t,k,v in events]==[(int(x['at_ns']),x['kind']) for x in prev],'old events')
        all_events.extend(dict(method=method,at_ns=t,reason=k,gap_ns=v) for t,k,v in events)
        middle=[(t,k) for t,k,_ in events if begin<=t<end]
        times=np.array([begin]+[t for t,k in middle]+[end])
        common.append(dict(method=method,begin_ns=begin,end_ns=end,rx=sum(k.endswith('_rx') for t,k in middle),
             board=sum(k.endswith('_board') for t,k in middle),max_between_events_ms=float(np.diff(times).max())/MS))
        if method=='direct':continue
        data=frame_rows(arr,frames,method)
        x,y,l=opportunities(rows,data,events,method)
        ref+=data;summary+=x;pieces+=y;phases+=l
    for name,values in zip(['全段事件','同段','逐侧','分组','逐对','相位'],[all_events,common,ref,summary,pieces,phases]):
        write(out/(name+'.csv'),values)
    p=vision/'视场巡检01';need(digest(p/'SHA256SUMS')=='bbaa6c4daeb302b9e0c5a3dea5e0b835e85b371e56af111bafd8bf9b0c2d1642','route')
    rig='双向对照/45/normal/normal/bounded/DW/ramp/P11_sr9_hybrid_normal/async.npz'
    traces=np.load(signed(p,rig))
    capture,updates=traces['capture'],traces['updates']
    require=(capture[:,6]==1)
    need(require.sum()==5300 and require[:5300].all() and capture[5300,1]==529400,'P11')
    dump(out/'证据.json',dict(frames=MANIFEST,history=digest(p/rig),last=capture[5299].tolist(),
      missing=capture[5300].tolist(),count_missing=int((~require).sum()),
      fault=updates[np.flatnonzero(updates[:,7])[0]].tolist(),
      source={f.name:digest(f) for f in Path(__file__).parent.glob('delivery*.py')}))
    print('OK',len(pieces),len(ref))

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
