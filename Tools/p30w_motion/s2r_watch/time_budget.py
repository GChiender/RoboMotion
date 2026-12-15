"""Conditional, veto-only sensitivity. No new time can extend a deadline."""
from pathlib import Path
import numpy as np
import csv
from .time_source import require,save,PINS
from .time_bound import history,band,project,guarded,MS
from s2r_blind.clock_probe import native
from s2r_blind.clock_limit import limits
RATE=(0,5000,50000)
CAP=(1,4,10,20)
def previous(name):
    p,=[p for p in PINS if p.name==name+'.csv']
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def envelope(frames,paths):
    streams=[(q[2],q[5])for q in paths.values()]
    result=[]
    for frame in frames:
        t=frame['v4l2_ns'];rx=frame['host_ns']
        q=history(streams,t,rx)
        rec=dict(seq=frame['seq'],camera=frame['camera'],start_ns=t,arrival_ns=rx,
                 mapped_ns=frame['stamp_ns'],events=0 if q is None else len(q[0]),
                 first_callback_ns=None if q is None else q[0,0],last_callback_ns=None if q is None else q[0,-1],
                 latest_rx_ns=None if q is None else q[1].max())
        if q is not None:
            require(q[0,-1]<=t and q[1].max()<=rx,'future')
        for ppm in RATE:
            values=band(*q,t,ppm)if q is not None else (None,)*3
            for k,v in zip(('min_path_ns','lower_plus_cap_ns','upper_ns'),values):
                rec[k+'_'+str(ppm)]=v
        result.append(rec)
    return result

def bound(rec,ppm,cap):
    if not rec['events']:return None
    return project(tuple(rec[k+'_'+str(ppm)] for k in ('min_path_ns','lower_plus_cap_ns','upper_ns')),cap*MS)

def audit(dest,rows,frames,events,paths):
    expected=[r for r in previous('整场') if r['session']=='D']
    replay=native('D')
    require(len(expected)==len(replay)==20 and
        all({k:str(v)for k,v in a.items()}==b for a,b in zip(replay,expected)),'baseline')
    save(dest/'原门控.csv',replay)
    source=[r for r in previous('容限')if r['source']=='rx']
    require(len(source)==1508,'source')
    env=envelope(frames,paths)
    save(dest/'速率.csv',env)
    eligible=[int(r['start_seq'])for r in source]
    rx=[w['received_ns']for w in rows]
    dd=[r['stamp_ns']+250*MS-r['conversion_ns'] for r in rows]
    pre=[]
    for i,r in zip(eligible,source,strict=True):
        v=limits(rx[i:i+24],dd[i:i+24])
        require(v['worst_ns']==int(r['worst_ns'])and v['best_ns']==int(r['best_ns']),'clock')
        pre.append(v)
    windows=[];summary=[];cutoffs=[]
    for ppm in RATE:
        for cap in CAP:
            checks=[bound(r,ppm,cap)for r in env]
            stricter=[];reasons=[];mismatch=[]
            for i,r in enumerate(rows):
                ij=slice(2*i,2*i+2)
                has=all(v['events'] for v in env[ij])
                dates=checks[ij]
                orig=dd[i]
                expiry=guarded(orig,dates,[v['uncertainty_ns'] for v in frames[ij]])
                require(expiry is None or expiry<=orig,'unwanted extension')
                reason='no_history' if not has else 'inconsistent' if expiry is None else 'ok'
                mismatch.append(int(expiry is not None and any(not lo<=v['stamp_ns']<=hi for (lo,hi),v in
                    zip(dates,frames[ij],strict=True))))
                reasons.append(reason)
                stricter.append(expiry)
                if cap==20:
                    cutoffs.append(dict(seq=i,ppm=ppm,cap_ms=cap,status=reason,original_ns=orig,
                        guarded_ns=expiry,shorter_ns=orig-expiry if expiry is not None else None,
                        mapped_outside=mismatch[-1],late_rx=int(rx[i]>orig),
                        late_guarded=int(rx[i]>expiry) if expiry is not None else None))
            selected=[]
            for i,baseline in zip(eligible,pre,strict=True):
                z=stricter[i:i+24];status=reasons[i:i+24]
                none=status.count('no_history'); bad=status.count('inconsistent')
                result=None
                if not none and not bad:
                    require(all(a<b for a,b in zip(z,z[1:])),'order')
                    result=limits(rx[i:i+24],z)
                    require(result['worst_ns']<=baseline['worst_ns']and result['best_ns']<=baseline['best_ns'],'cap')
                selected.append(dict(start_seq=i,end_seq=i+23,ppm=ppm,cap_ms=cap,no_history=none,
                    inconsistent=bad,limitable=int(result is not None),original_worst_ns=baseline['worst_ns'],
                    guarded_worst_ns=result['worst_ns'] if result else None,
                    original_best_ns=baseline['best_ns'],guarded_best_ns=result['best_ns'] if result else None))
            windows+=selected
            valid=[v for v in selected if v['limitable']]
            count=sum(v is not None for v in stricter)
            summary.append(dict(ppm=ppm,cap_ms=cap,pairs=len(rows),no_history=reasons.count('no_history'),
                inconsistent=reasons.count('inconsistent'),limitable=count,original_outside=sum(mismatch),
                shortened=sum(x is not None and x<d for x,d in zip(stricter,dd)),
                assumed_windows=len(selected),supported_windows=len(valid),
                prior_all=sum(v['original_worst_ns']>=0 for v in valid),
                all_at_zero=sum(v['guarded_worst_ns']>=0 for v in valid),
                prior_any=sum(v['original_best_ns']>=0 for v in valid),
                any_at_zero=sum(v['guarded_best_ns']>=0 for v in valid),
                any_at_ten=sum(v['guarded_best_ns']>=10*MS for v in valid),
                best_all_ns=max((v['guarded_worst_ns'] for v in valid),default=None)))
    save(dest/'窗口.csv',windows)
    save(dest/'期限.csv',cutoffs)
    save(dest/'对照.csv',summary)
    print('baseline',len(replay),sum(v['permits_early']for v in replay),'windows',len(windows),'rates',len(env))

def spans(dest,items):
    """Audit *previous* expiry vs next pair, including below-zero margins.

    The 100 ms diagnostic is a sensitivity difference only. It is never
    emitted to the gate or substituted for the original deadline.
    """
    with (dest/'期限.csv').open(encoding='utf-8-sig')as f:
        rows=[r for r in csv.DictReader(f) if r['ppm']=='50000']
    out=[]
    for i in range(1,len(rows)):
        before=items[2*i-2:2*i]
        current=items[2*i:2*i+2]
        rx=max(int(v['rx_ns'])for v in current)
        anchor=min(before,key=lambda r:r['stamp_ns'])
        shift=min(r['stamp_ns']+r['short_minus_original_ns']for r in before)-anchor['stamp_ns']
        old_exp=int(rows[i-1]['original_ns'])
        new=rows[i-1]['guarded_ns']
        out.append(dict(seq=i,main=int(4474<=i<=5048),previous_anchor=anchor['source'],
            previous_anchor_age_ns=anchor['anchor_age_ns'],original_expiry_ns=old_exp,received_ns=rx,
            slack_ns=old_exp-rx,shift100_ns=shift,guarded_slack_ns=int(new)-rx if new else None,
            unresolved=int(not new),late=int(old_exp<rx),history_sensitive=int(old_exp<rx<=old_exp+shift)))
    save(dest/'相邻.csv',out)
