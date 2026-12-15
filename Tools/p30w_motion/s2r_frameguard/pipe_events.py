"""One-way alarm forwarding. Every clearance still comes from the original complete gate."""
import numpy as np
from s2r_async.recorded import Original
from s2r_pairpath.link import require
from .pipe import earlier,MS,STEP


def classify(v,people):
    return bool(v['near'] or v['uncertain'] or (not people and v['alarm']))


def hints(row,g,people,delay):
    # Existing first-tier hints are already in the gate. Only add positive side-complete events.
    old=min((at for at,person,_ in row['early'] if not people or person),default=None)
    sides=[(at,classify(v['full'],people)) for at,v in zip(g['complete'],g['views'],strict=True)]
    done=row['ready_ns']
    require(any(x[1] for x in sides)==row['people_risk' if people else 'alarm'],'payload')
    return old,earlier(old,done,sides,delay)


def supplement(rows,gpu,delay):
    """Generate a side-channel trace. No partial clearance, deadline, link, or final payload changes."""
    out=[]
    for r,g in zip(rows,gpu,strict=True):
        events=list(r['early'])
        emitted=any(person for _,person,_ in events)
        seen=bool(events)
        for at,v in zip(g['complete'],g['views'],strict=True):
            # All first-stage reports predate the first side completion.
            risk=classify(v['full'],True)
            alarm=classify(v['full'],False)
            if alarm and (not seen or risk and not emitted) and at+delay<g['done']:
                events.append([at+delay,risk,v['camera']])
                seen=True
                emitted=emitted or risk
        for people in (True,False):
            expected=hints(r,g,people,delay)[1]
            actual=min((a for a,p,c in events if p or not people),default=None)
            require(expected==actual,'positive channel')
        out.append(dict(r,early=events))
    return out


def compare(session,rows,gpu):
    values=[]
    for people in (False,True):
        kind='people' if people else 'alarm'
        mask=[r['people_risk' if people else 'alarm'] for r in rows]
        first=np.array([any(classify(v['first'],people) for v in g['views']) for g in gpu])
        onset=np.r_[False,~np.array(mask[:-1])&np.array(mask[1:])]
        missed=np.asarray(mask)&~first
        strict=[r['strict_links'] and not r['invalid'] for r in rows]
        origin=rows[0]['ready_ns']
        # Two positive paths. Existing first-stage hints and additional complete-side callbacks.
        for delay in (0,100000,1000000):
            old,new=[np.array([a if a is not None else r['ready_ns'] for a,r in zip(col,rows)])
                       for col in zip(*(hints(r,g,people,delay) for r,g in zip(rows,gpu,strict=True)))]
            require(np.all(old>=new),'late delivery')
            advance=old-new
            phases=origin+np.arange(20)*MS
            def ticks(at):return (at[:,None]-phases[None,:]+STEP-1)//STEP
            dt=ticks(old)-ticks(new)
            for subset,ix in [('all',np.asarray(mask)),('rising',onset)]:
                vals=dt[ix]
                eligible=advance[ix]>0
                values.append(dict(session=session,kind=kind,subset=subset,emit_us=delay//1000,
                    events=int(ix.sum()),missed_by_first=int((ix&missed).sum()),
                    missed_valid_pair=int((ix&missed&strict).sum()),earlier_events=int(eligible.sum()),
                    prior_phase0_advanced=int((vals[:,0]>0).sum()),
                    any_phase_advanced=int((vals>0).any(1).sum()),every_phase_advanced=int((vals>0).all(1).sum()),
                    advanced_event_phases=int((vals>0).sum()),total_event_phases=int(vals.size),
                    lead_p50_us=float(np.median(advance[ix][eligible]))/1000 if eligible.any() else None,
                    lead_max_us=int(advance[ix].max())/1000 if eligible.any() else None))
    return values


def replay(session,rows,gpu,faults):
    # A zero-cost callback is an upper bound. Existing code exposes the full record only at done.
    candidate=supplement(rows,gpu,0)
    offsets=[]
    end=max(rows[-1]['ready_ns'],max((t for t,_ in faults),default=0))
    for phase in range(20):
        start=rows[0]['ready_ns']+phase*MS
        old,new=[Original(z,'early',faults) for z in (rows,candidate)]
        totals=[0]*9
        for at in range(start,end+STEP,STEP):
            a,b=old.tick(at),new.tick(at)
            require(a['full']==b['full'] and a['issues']==b['issues'] and a['age_ns']==b['age_ns']
                and a['telemetry']==b['telemetry'] and (not b['admit'] or a['admit'])
                and (not a['block'] or b['block']) and (not a['person'] or b['person']),'safety regression')
            totals[0]+=1
            totals[1]+=len(a['full'])
            totals[2]+=a['admit']
            totals[3]+=b['admit']
            totals[4]+=b['block'] and not a['block']
            totals[5]+=b['person'] and not a['person']
            totals[6]+=b['invalid']
            totals[7]+=b['block'] and not a['block'] and not a['invalid']
            totals[8]+=len(b['alerts'])-len(a['alerts'])
        require(totals[1]==len(rows),'gate coverage')
        offsets.append(dict(session=session,phase_ms=phase,ticks=totals[0],published=totals[1],
            old_clear=totals[2],candidate_clear=totals[3],extra_alarm_ticks=totals[4],
            extra_people_ticks=totals[5],invalid_ticks=totals[6],earlier_before_latch=totals[7],
            added_notes=totals[8]))
    return offsets
