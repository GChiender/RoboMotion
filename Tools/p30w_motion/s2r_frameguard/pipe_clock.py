"""Archived clock analysis. Host arrival, measured compute and board bounds kept separate."""
import numpy as np
from s2r_pairpath.link import require, history
from s2r_pairpath.link_source import camera
from .pipe import MS, STEP, TTL, slack, split


def pairs(session):
    for (epoch,_boot),sides in sorted(camera(session).items()):
        a,b=sides
        ids,j,k=np.intersect1d(a[:,0],b[:,0],assume_unique=True,return_indices=True)
        yield session+str(epoch),np.stack([a[j],b[k]],axis=1),len(a)+len(b)-2*len(ids)


def block_lengths(eligible):
    # Each run counts pairs, not links. A failed link is an unconditional break.
    return np.diff(np.r_[-1,np.flatnonzero(~eligible),len(eligible)])


def envelope(name,raw,unpaired,witnesses):
    seq=raw[:,0,0]
    v=raw[:,:,1]
    margin=raw[:,:,7].max(1)
    stamp=v.min(1)
    dq=raw[:,:,2].max(1)
    require((np.diff(stamp)>0).all() and (dq>=v.max(1)).all(),'timestamps')
    sync=(v.max(1)-stamp+raw[:,:,7].sum(1))<=10*MS
    gap=(np.diff(seq)!=1)
    threshold=stamp[:-1]+TTL-STEP-margin[:-1]
    same=history(raw[:,:,2],raw[:,:,3])
    stress=history(raw[:,:,2],raw[:,:,3],10_000)
    out=[]
    for label,t in [('board',dq),('host_floor',dq+same),('host_floor_1pct',dq+stress)]:
        space=threshold-t[1:]
        both=~gap&sync[:-1]&sync[1:]
        if label!='board':
            # Independent witness using one observed pair of same-machine differences.
            # If even this floor has missed TTL, no choice of control phase can rescue the link.
            pos=np.flatnonzero(both)
            i=int(pos[np.argmin(space[both])])+1
            q,h=raw[:,:,2],raw[:,:,3]
            j0=int(np.searchsorted(dq,dq[i]-5_000*MS))
            num=101 if label=='host_floor_1pct' else 100
            bound=(h[i].max()-h[j0:i+1])*100//num+q[j0:i+1]
            mask=q[j0:i+1]>=dq[i]-5_000*MS
            j,k=np.unravel_index(np.argmax(np.where(mask,bound,-1)),bound.shape)
            require(int(bound[j,k])==int(t[i]),'lower bound witness')
            ref=j+j0
            worst=threshold[i-1]+STEP-t[i]
            witnesses.append(dict(epoch=name,source=label,rate_upper=num/100,checked=len(pos),
                impossible_even_immediate=int((space[both]+STEP<0).sum()),seq=int(seq[i]),
                witness_seq=int(seq[ref]),witness_view=('front','rear')[k],
                host_delta_ns=int(h[i].max()-h[ref,k]),
                prior_exposure_to_witness_dq_ns=int(q[ref,k]-stamp[i-1]),uncertainty_ns=int(margin[i-1]),
                slack_without_tick_ns=int(worst)))
        for val in (0,5,10,15,20,25,30):
            good=both&(space>=val*MS)
            series=block_lengths(good)
            out.append(dict(epoch=name,source=label,extra_ms=val,pairs=len(raw),unpaired=unpaired,
                missing_ids=int(np.diff(seq).sum()-len(seq)+1),breaks=int(gap.sum()),
                unsynced_pairs=int((~sync).sum()),eligible_for_timing=int(both.sum()),
                short_of_reserve=int((both&~good).sum()),admissible_links=int(good.sum()),
                first_window_pairs=int(series[0]) if sync[0] else 0,max_window_pairs=int(series.max()),
                p01_budget_ms=round(float(np.percentile(space[both],1))/MS,6) if both.any() else None,
                min_budget_ms=round(float(space[both].min())/MS,6) if both.any() else None))
    return out


def trace(session,raw,rows,frames,gpu):
    ids=np.array([x['seq'] for x in gpu])
    source=raw[np.searchsorted(raw[:,0,0],ids)]
    require(np.array_equal(ids,source[:,0,0]) and np.all(np.diff(ids)==1),'real sequence')
    stamps=source[:,:,1].min(1)
    margin=source[:,:,7].max(1)
    due=source[:,:,3]
    dg=source[:,:,2].max(1)
    costs=[]
    worker=([0,0],0)
    barrier=([0,0],0)
    for i,(g,r) in enumerate(zip(gpu,rows,strict=True)):
        pair=frames[i*2:i*2+2]
        require(g['due']==due[i,::-1].tolist() and [f['v4l2_ns'] for f in pair]==source[i,::-1,1].tolist()
            and r['conversion_ns']==margin[i],'epoch binding')
        spent=[a-b for a,b in zip(g['end'],g['begin'])]
        work=g['done']-g['infer']
        queue=g['arr']
        worker=split(*worker,queue,spent,work)
        barrier=split(*barrier,[max(queue)]*2,spent,work)
        require(worker[1]<=g['done'] and worker[1]<=barrier[1],'work conservation')
        # Match the parent conversion (host time relative to the older estimated exposure).
        origin=r['stamp_ns']
        costs.append([v-origin for v in [g['done'],barrier[1],worker[1],max(g['first']),
                    min(g['first']),max(g['due'])]]+[work])
    # D seq 7 matches the published 32-map replay. C covers the complete scored segment.
    start=7 if session=='D' else 0
    ids,stamps,margin,dg=[v[start:] for v in (ids,stamps,margin,dg)]
    rel=source[start, :,1].max()
    native,barrier,independent,first,initial,host,work=np.array(costs[start:]).T
    require((stamps+host>=dg).all(),'host estimate preceding dequeue')
    modes=[('native',stamps+native),('join_decode',stamps+barrier),('staggered',stamps+independent),
           ('first_both_rejected',stamps+first),('first_either_rejected',stamps+initial),
           ('host_zero_work',stamps+host),('board_compute_only',dg+work),('board_zero_work',dg)]
    rows=[]
    for mode,result in modes:
        delta=stamps+native-result
        budget=stamps[:-1]+TTL-margin[:-1]-result[1:]
        for a in (0,len(stamps)//2,len(stamps)-2):
            require(slack(int(stamps[a]),int(margin[a]),int(result[a+1]),1)==budget[a]-STEP,'deadline')
        phases=np.arange(20,dtype=np.int64)*MS
        waits=(rel-result[None,1:]-phases[:,None])%STEP
        good=waits<=budget
        best,bad=good.sum(1).max(),good.sum(1).min()
        ok=good[0]
        rows.append(dict(session=session,mode=mode,start_seq=int(ids[0]),last_seq=int(ids[-1]),pairs=len(stamps),
            median_service_saved_ms=round(float(np.median(delta))/MS,6),p95_saved_ms=round(float(np.percentile(delta,95))/MS,6),
            median_age_ms=round(float(np.median(result-stamps))/MS,6),links=len(budget),
            eligible_now=int((budget>=0).sum()),eligible_all_phase_reserve=int((budget>=STEP).sum()),
            eligible_phase0=int(ok.sum()),missed_phase0=int((~ok).sum()),eligible_best_phase=int(best),
            eligible_worst_phase=int(bad),perfect_phases=int(good.all(1).sum()),
            first_unmet_seq=int(ids[1:][~ok][0]) if (~ok).any() else None,
            max_window_pairs=int(block_lengths(ok).max()),
            worst_shortfall_ms=round(float((STEP-budget).max())/MS,6)))
    return rows


def forks(name,raw):
    from .pipe import lane_limits
    seq=raw[:,0,0]
    stamp=raw[:,:,1]
    margin=raw[:,:,7]
    dq=raw[:,:,2]
    ok=stamp.max(1)-stamp.min(1)+margin.sum(1)<=10*MS
    adjacent=np.diff(seq)==1
    good=ok[:-1]&ok[1:]&adjacent
    assert good.any()
    ids=seq[1:][good]
    limits=np.array([lane_limits(int(stamp[i].min()),int(margin[i].max()),dq[i+1].tolist(),1,0)
                       for i in np.flatnonzero(good)])
    own=stamp[:-1].min(1)[good,None]+TTL-STEP-margin[:-1].max(1)[good,None]-dq[1:][good]
    require(np.array_equal(own,limits),'per-branch arithmetic')
    results=[]
    for k,label in enumerate(('front','rear')):
        budget=limits[:,k]
        cross=abs(stamp[1:,k]-stamp[:-1,1-k])+margin[1:,k]+margin[:-1,1-k]
        shift=cross[adjacent]
        results.append(dict(epoch=name,view=label,links=len(ids),
            nearest_cross_ms=float(shift.min())/MS,shifted_within_10ms=int((shift<=10*MS).sum()),
            limiting_seq=int(ids[np.argmin(budget)]),min_lane_plus_joint_ms=float(budget.min())/MS,
            p01_ms=round(float(np.percentile(budget,1))/MS,6),p50_ms=round(float(np.median(budget))/MS,6),
            already_late=int((budget<0).sum()),first_on_board=int((dq[1:,k][good]<dq[1:,1-k][good]).sum())))
    return results
