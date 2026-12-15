"""Independent integer reconstruction, including a device-residence lower bound."""
from pathlib import Path
import json,sys,csv,hashlib
import numpy as np
from .budget_replay import D,ROOT,read,save,require,HASH,digest
from .budget_core import ceiling,STEP,TTL,MS
from s2r_rgb.fresh import SOURCE

def table(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def check(dest):
    for path,sha in HASH.items():require(digest(path)==sha,'input')
    stats=table(dest/'时效汇总.csv')
    phases=table(dest/'相位.csv')
    events=table(dest/'告警边沿.csv')
    rows=table(dest/'交付时间.csv')
    require(len(phases)==120 and len(rows)==35103,'scope')
    bounds=[];comparisons=[];detail=[]
    for session in 'CD':
        rx=read((ROOT/'delivery' if session=='C' else D)/'full.jsonl')
        raw=read((ROOT/'replay' if session=='C' else D)/'gpu.jsonl')
        frames=read((ROOT/'clock' if session=='C' else D)/'frames.jsonl')
        stamps=np.array([r['stamp_ns'] for r in rx])
        waits=np.array([max(v['dequeue_ns']for v in frames[i*2:i*2+2]) for i in range(len(rx))])
        deadline=stamps+TTL-np.array([r['conversion_ns']for r in rx])
        actual=np.array([max(r['due'])for r in raw]);end=np.array([r['done']for r in raw])
        phases_ns=end[0]+np.arange(20)*MS
        for label,start in [('host',actual),('device_lower',stamps+waits)]:
            headroom=np.array([ceiling(a,b)for a,b in zip(deadline[:-1],start[1:])])
            for pc in (0,50,80,100):
                # Per-frame optimistic sensitivity. No additional queue wait here.
                done=start+((end-actual)*pc+99)//100
                margin=deadline[:-1]-done[1:]
                bounds.append(dict(session=session,receive=label,service=pc,n=len(margin),
                      min_dequeue_ms=waits.min()/MS,median_dequeue_ms=float(np.median(waits))/MS,
                      eligible=int(sum(margin>=0)),tick_safe=int(sum(margin>=STEP)),
                      p50_headroom_ms=float(np.median(headroom))/MS,p05_headroom_ms=float(np.percentile(headroom,5))/MS,
                      max_permitted_service_ms=headroom.max()/MS,margin_median_ms=float(np.median(margin))/MS))
        for profile in ('native','cap30','goal'):
            def sel(data):return [r for r in data if r['session']==session and r['profile']==profile]
            rr=sel(rows);pp=sel(phases);ss,=sel(stats)
            ready=np.array([int(r['ready_ns'])for r in rr])
            arrival=np.array([int(r['received_ns'])for r in rr])
            first=[int(v['first_positive_ns']) if v['first_positive_ns'] else None for v in rr]
            if profile=='native':require(np.all(ready==end) and np.all(arrival==actual),'native')
            else:
                pc=80 if profile=='goal' else 100
                require(np.all(arrival==stamps+30*MS),'arrival')
                require(np.all(ready==np.maximum(np.r_[0,ready[:-1]],arrival)+((end-actual)*pc+99)//100),'timeline')
            gap=deadline[:-1]-ready[1:]
            require(int(ss['full_tick_margin'])==int(sum(gap>=STEP)),'coverage')
            def ticks(values):return -np.floor_divide(phases_ns[:,None]-values[None,:],STEP)
            seen=ticks(ready)
            deficits=(phases_ns[:,None]+STEP*seen[:,1:])>deadline[:-1]
            require(np.all(deficits.sum(axis=1)==np.array([int(r['clock_breaks']) for r in pp])),'phase breaks')
            require(not any(int(r['permits_full']) or int(r['permits_early']) for r in pp),'reference')
            alerts=np.array([any(v['full']['alarm']for v in r['views'])for r in raw])
            edge=np.flatnonzero(alerts[1:]&~alerts[:-1])+1
            entries=[r for r in sel(events)if r['category']=='alarm']
            require(len(entries)==len(edge),'onsets')
            first_ns=[]
            for i in edge:
                g=raw[i]
                early=[u for u,w in zip(g['first'],g['views'],strict=True)if w['first']['alarm']]
                if not early:require(first[i] is None,'phantom')
                else:
                    value=min(early) if profile=='native' else max(ready[i-1],arrival[i])+((min(early)-actual[i])*pc+99)//100
                    require(value==first[i],'tip arrival')
                first_ns.append(first[i] or ready[i])
            delta=seen[:,edge]-ticks(np.asarray(first_ns,dtype=np.int64))
            require(all(list(map(int,r['shifts'].split('|')))==list(col) for r,col in zip(entries,delta.T,strict=True)),'lead')
            lead=np.array([int(r['full_ns'])-int(r['early_ns'])for r in entries if r['early_ns']])
            bins=np.bincount(delta.ravel(),minlength=4)
            comparisons.append(dict(session=session,profile=profile,onsets=len(entries),earlier=len(lead),
                prior_three=sum(int(r['prior_three_negative']) for r in entries),
                prior_three_with_tip=sum(int(r['prior_three_negative']) and int(r['positive'])for r in entries),
                lead_p50_ms=float(np.median(lead))/MS if len(lead) else None,lead_p95_ms=float(np.percentile(lead,95))/MS if len(lead) else None,
                all_20_phases=sum(int(r['minimum_ticks'])>0 for r in entries),same=bins[0],earlier1=bins[1],earlier2=bins[2],earlier3=bins[3]))
        if session=='D':
            for i in range(5094,5101):
                for k,g in enumerate(raw[i]['views']):
                    x=frames[2*i+k]
                    stem=SOURCE/'同步影像'/x['camera']/('%07d.jsonl'%x['segment'])
                    line=read(stem)[x['idx']]
                    with stem.with_suffix('.mjpg').open('rb') as fp:
                        fp.seek(line['offset_bytes'])
                        require(hashlib.sha256(fp.read(line['length_bytes'])).hexdigest()==g['sha256']==x['sha256'],'JPEG')
                    detail.append(dict(seq=i,camera=x['camera'],segment=x['segment'],idx=x['idx'],sha256=x['sha256'],
                         board_ns=x['board_ns'],v4l2_ns=x['v4l2_ns'],first='|'.join(g['first']['alarm_reasons']),
                         full='|'.join(g['full']['alarm_reasons']),tip_ns=raw[i]['first'][k],ready_ns=raw[i]['done']))
    for filename,records in [('服务预算',bounds),('边沿分布',comparisons),('D5098',detail)]:save(dest/(filename+'.csv'),records)
    print('verified',len(rows),len(phases),len(events),len(detail))
if __name__=='__main__':check(Path(sys.argv[1]))
