"""Per-opening delivery evidence. Never treat a host-board raw offset as an elapsed interval."""
import numpy as np
from .link import M,anchor,join,require,history


def rounded(x):
    return round(float(x),6) if np.isfinite(x) else None


def stats(z):
    finite=z[np.isfinite(z)]/M
    keys=['min','p05','p50','p95','p99','max']
    points=np.percentile(finite,[0,5,50,95,99,100]) if len(finite) else [np.nan]*6
    return dict(n=len(finite),**dict(zip(keys,map(rounded,points))))


def analyse(data,transport):
    lo,hi,t=transport
    v,q,h,stamp=[data[:,:,j] for j in (1,2,3,4)]
    out=join(v,q,h)
    ref=[anchor(t[:,0],t[:,1],stamp[:,k],h[:,k]) for k in range(2)]
    lag,age,count=[np.column_stack([a[k] for a in ref]) for k in ('lag','age','count')]
    live=((h>=lo)&(h<hi)).all(1)
    stable=live&(age<=10*M).all(1)&(count>=100).all(1)
    est=(h.max(1)[:,None]-h+lag).max(1)
    local=history(q,h)
    stress=history(q,h,10000)
    require(np.all(local>=out['floor']) and np.all(local>=stress),'history lower bound')
    conflict=stable&(((lag-(q-v))<0).any(1)|(est<out['board']+local))
    eligible=stable
    stable=stable&~conflict
    estimate=np.where(stable,est,np.nan)
    bound=out['board']+out['floor']
    floor_1pct=join(v,q,h,10000)['floor']
    side=lag-(q-v)
    out.update(local_floor=out['board']+local,local_stress=out['board']+stress,
               history_tail=local,conflict=conflict,raw_imu=np.where(live,est,np.nan),
               candidate_imu=np.where(eligible,est,np.nan),candidate_path=np.where(eligible,est-out['board'],np.nan),
               board_front=q[:,0]-v[:,0],board_rear=q[:,1]-v[:,1],
               base_floor=bound,stress_floor=out['board']+floor_1pct,
               pair_imu=estimate,path_imu=estimate-out['board'],
               front_imu=np.where(stable,side[:,0],np.nan),rear_imu=np.where(stable,side[:,1],np.nan),
               front_wait=h.max(1)-h[:,0],rear_wait=h.max(1)-h[:,1],
               source_skew=v[:,1]-v[:,0],dq_skew=q[:,1]-q[:,0],
               uncertainty=data[:,:,7].max(1),wall_diff=(data[:,:,6]-stamp).mean(1),
               bytes=data[:,:,5].sum(1),seq=data[:,0,0],supported=stable,age=age.max(1),lag=lag,
               outside=~live,few=(count<100).any(1),stale=(age>10*M).any(1),
               mapped_skew=(h[:,1]-h[:,0])-(lag[:,1]-lag[:,0])-(v[:,1]-v[:,0]))
    return out


def summarize(name,window,p,mask,tables):
    vals={k:v[mask] for k,v in p.items()}
    metrics=('source_skew','board_front','board_rear','board','dq_skew','rx_delta','peer',
             'front_wait','rear_wait','floor','base_floor','stress_floor','local_floor','local_stress','history_tail','front_imu','rear_imu','candidate_imu','candidate_path',
             'path_imu','pair_imu','mapped_skew','uncertainty','wall_diff')
    for k in metrics:
        tables['开流时序'].append(dict(stream=name,window=window,metric=k,**stats(vals[k])))
    n=int(mask.sum())
    counts=lambda k:int(vals[k].sum())
    row=dict(stream=name,window=window,n=n,imu_supported=counts('supported'),outside_transport=counts('outside'),
             under100=counts('few'),prior_gt10=counts('stale'),rx_order_swapped=counts('switch'),
             rear_rx_last=int((vals['rx_delta']>0).sum()),board_gt150=int((vals['board']>150*M).sum()),
             floor_gt150=int((vals['base_floor']>150*M).sum()),est_gt150=int((vals['pair_imu']>150*M).sum()),
             conflict=counts('conflict'),history_above250=int((vals['local_floor']>250*M).sum()),
             raw_below_board=int((vals['raw_imu']<vals['board']).sum()))
    for k in ('board','floor','base_floor','local_floor','local_stress','path_imu','pair_imu'):
        q=stats(vals[k])
        row.update({k+'_'+key:q[key] for key in ('p50','p95','max')})
    tables['到达下界'].append(row)
    y=vals['candidate_imu']
    audit=dict(stream=name,window=window,candidates=int(np.isfinite(y).sum()),retained=counts('supported'))
    for k in ('board','base_floor','local_floor','local_stress'):
        diff=vals[k]-y
        audit[k+'_violations']=int((diff>0).sum())
        audit[k+'_short_ms']=rounded(max(0,np.nanmax(diff)/M))
    tables['时钟冲突'].append(audit)


def size_groups(name,label,p,mask,tables):
    y=p['path_imu']
    b=p['bytes']
    ix=mask&p['supported']
    if ix.sum()<20:
        return
    lo,hi=np.percentile(b[ix],[10,90])
    for group,sel in [('all',ix),('small',ix&(b<=lo)),('large',ix&(b>=hi))]:
        v=b[sel]
        lag=y[sel]
        floor=p['floor'][sel]
        cor=np.corrcoef(v,lag)[0,1] if np.ptp(v)>0 and np.ptp(lag)>0 else np.nan
        tables['帧量分层'].append(dict(stream=name,window=label,group=group,n=len(v),
                min_bytes=int(v.min()),p50_bytes=rounded(np.median(v)),max_bytes=int(v.max()),
                floor_p50_ms=stats(floor)['p50'],path_p50_ms=stats(lag)['p50'],
                path_p95_ms=stats(lag)['p95'],path_max_ms=stats(lag)['max'],
                size_path_pearson=rounded(cor)))
    # Matched neighbouring changes within each opening, only uninterrupted accepted pairs.
    ok=ix[:-1]&ix[1:]&(np.diff(p['seq'])==1)
    dx=np.diff(b)[ok]/10000
    dy=np.diff(y)[ok]/M
    if len(dx)>1 and np.ptp(dx)>0:
        tables['邻对变化'].append(dict(stream=name,window=label,n=len(dx),
                pearson=rounded(np.corrcoef(dx,dy)[0,1]),
                ols_ms_per_10000_bytes=rounded(np.sum(dx*dy)/np.sum(dx**2)),
                share_same_direction=rounded(np.mean(dx*dy>0))))


def record(name,p,data,raw,masks,tables):
    for window,mask in masks.items():
        summarize(name,window,p,mask,tables)
        if window!='full':
            size_groups(name,window,p,mask,tables)
    for cam,x in zip(('front','rear'),raw):
        neighbor=np.diff(x[:,0])==1
        dt=x[:-1,2]-x[1:,1]
        eligible=neighbor&(np.diff(x[:,1])<=150*M)
        tables['出队与下一帧'].append(dict(stream=name,camera=cam,n=len(x),
            near_1ms=int((eligible&(abs(dt)<=M)).sum()),**{'delta_'+k:v for k,v in stats(dt[eligible]).items()}))
    seq=p['seq']
    reasons={}
    def flag(ix,text):
        for i in ix:
            reasons.setdefault(i,[]).append(text)
    flag(np.flatnonzero(~masks['regular']),'rejected')
    flag(np.flatnonzero(p['pair_imu']>160*M),'estimated_age_gt160')
    flag(np.flatnonzero(p['conflict']),'clock_conflict')
    flag(np.flatnonzero(p['local_floor']>160*M),'history_gt160')
    flag(np.argsort(p['bytes'],kind='stable')[-3:],'top_bytes')
    accepted=np.flatnonzero(masks['regular']&p['supported'])
    flag(accepted[np.argsort(p['path_imu'][accepted],kind='stable')[-3:]],'top_path')
    for i,why in sorted(reasons.items()):
        row=dict(stream=name,seq=int(seq[i]),reason='|'.join(why),
                 front_bytes=int(data[i,0,5]),rear_bytes=int(data[i,1,5]),imu_supported=int(p['supported'][i]))
        for k in ('board_front','board_rear','board','peer','floor','base_floor','local_floor','local_stress','path_imu','pair_imu'):
            row[k+'_ms']=rounded(p[k][i]/M)
        row.update(raw_anchor_ms=rounded(p['raw_imu'][i]/M),history_tail_ms=rounded(p['history_tail'][i]/M))
        tables['积压'].append(row)
