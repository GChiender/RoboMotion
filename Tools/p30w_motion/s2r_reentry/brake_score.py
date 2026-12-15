"""Independent evidence joins for frozen long-transition vs. first-stop control."""
from pathlib import Path
import sys
import numpy as np

from s2r_clearview import grade
from s2r_crossing import grade as prior, settle_score, metrics
from s2r_coasting import check, inspect_stop as stop
from s2r_precision.measure import holds
from . import brake
from .brake import load,write,sha,require,BASE

CLOCK=('first_permit','watch_ms','release_ms','warning_ms','entry_ms','appearance_ms','strict500',
       'restarts','resume_ms','zero_overlap','body_fixed_ms','upstream_fixed_ms','cmd_fixed_ms')
# One-based task number prevents selecting the outbound visit to a repeated location.
FOCUS={'U801':(35,[1.8,5.6]),'U812':(29,[6.6,10.]),'U814':(27,[6.6,10.]),'U822':(12,[8.1,6.6])}


def same_clock(a,b,first,horizon):
    require(all(a[k]==b[k] for k in CLOCK),'different initial crossing')
    require(first==-1 or first>=horizon,'difference during initial interval')


def segment(steps,cmd,step):
    """A full-command zero hold is assigned to the task at its first tick."""
    if (steps.ndim!=1 or cmd.shape!=(len(steps),3) or not np.isfinite(cmd).all()
            or not np.isfinite(steps).all() or not np.all(steps==steps.astype(int))):
        raise ValueError('invalid steps or commands')
    zero=np.max(abs(cmd),axis=1)<=1e-10
    spans=np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape(-1,2)
    choices=[(int(a),int(b)) for a,b in spans if a>0 and int(steps[a])==step-1]
    require(len(choices)<=1,'ambiguous target stop')
    return choices[0] if choices else None


def angles(yaw,a,b,goal):
    """Yaw at command time, then a fixed horizon, plus post-step peak like prior holds()."""
    if (yaw.ndim!=1 or not 0<=a<b<len(yaw) or not np.isfinite(yaw[a:b+1]).all()
            or not np.isfinite(goal)):
        raise ValueError('incomplete angle data')
    change=stop.delta(yaw[a:b+1],yaw[a])
    error=stop.delta(yaw[a:b+1],goal)
    return dict(start_deg=error[0],change120_deg=change[6] if b-a>=6 else None,
                change400_deg=change[20] if b-a>=20 else None,
                change1400_deg=change[70] if b-a>=70 else None,
                angle1400_deg=error[70] if b-a>=70 else None,
                peak_deg=abs(stop.delta(yaw[a+1:b+1],yaw[a+1])).max(),end_deg=error[-1])


def geometric(doc,scene,depth,obs,goal,a,b):
    """Re-fit only the geometry frame in this hold. Do not inherit a previous receipt."""
    require(len(depth)==len(doc['geometry']),'geometry count')
    ix=[j for j,ev in enumerate(doc['geometry']) if a*20<=ev['ms']<=b*20 and ev['goal']==goal]
    require(len(ix)<=1,'repeated arrival test')
    fields=dict(arrival_ms=None,arrival_stamp_ms=None,arrival_error_deg=None,arrival_pad_deg=None,
                arrival_bound_deg=None,arrival_ok=None,arrival_bound_mm=None)
    if not ix:
        return fields
    i=ix[0]
    event=doc['geometry'][i]
    t=event['ms']
    stamp=t-100
    require(np.allclose(event['prior'],obs[stamp//20,2:5],atol=1.e-12,rtol=0),'geometry clock')
    frame=dict(stamp_ms=stamp,depth_mm=depth[i],calibration=stop.land.CALIBRATION)
    result=stop.land.GeometryGate(scene).check(t,frame,event['prior'],goal)
    require(event['result']==result and result['age_ms']==100,'arrival replay')
    fields.update(arrival_ms=t,arrival_stamp_ms=stamp,arrival_error_deg=result['error_deg'],
                  arrival_pad_deg=result['yaw_pad_deg'],arrival_ok=int(result['allow']),
                  arrival_bound_deg=result['error_deg']+result['yaw_pad_deg'],
                  arrival_bound_mm=1000*(result['error_m']+result['position_pad_m']))
    return fields


def scans(folder,scene,mon,obs,yaw,a,b):
    """Re-fit monitor depth at the recorded cadence up to the first veto or next motion."""
    with np.load(folder/'monitor.npz') as z:
        stamps,depth,ticks=z['stamps'],z['depth'],z['ticks'][160:]
    require(ticks[a-1,1]==0 and np.all(ticks[a:b,1]==1) and
            np.array_equal(ticks[a:b,0],obs[a:b,0]+20),'monitor clock')
    start=(a+1)*20
    alarm=mon['first_alarm']
    end=min(b*20,alarm) if alarm is not None else b*20
    values=[]
    gauge=stop.watch.Watch()
    with stop.matrix.scenario('lens'):
        gate=stop.watch.GeometryGate(scene)
        for t in range(start,end+1,20):
            pair=None
            if t>start and (t-start)%100==0:
                i,=np.flatnonzero(stamps[:,0]==t)
                _,stamp,*prior=stamps[i]
                require(stamp==t-100 and np.allclose(prior,obs[int(stamp)//20,2:5],atol=1.e-12,rtol=0),'monitor stamp')
                frame=dict(stamp_ms=int(stamp),calibration=stop.matrix.optics.CAL,depth_mm=depth[i])
                pair=stop.watch.observe(t,gate,frame,prior)
            veto=gauge.update(t,True,pair)
            require(veto==(mon['alarm'] if alarm==t else None),'veto disagreement')
            if pair is None:continue
            stamp,_,fit=pair
            if not values:anchor=fit
            shift=abs(stop.delta(fit['yaw_rad'],anchor['yaw_rad']))
            bound=shift+anchor['yaw_pad_deg']+fit['yaw_pad_deg']
            require(abs(bound-gauge.yaw)<1.e-9,'rotation bound')
            values.append(dict(watch_peak_deg=bound,watch_peak_ms=t,watch_stamp_ms=stamp,
                               watch_change_deg=shift,watch_actual_deg=stop.delta(yaw[stamp//20],yaw[a+1]),
                               watch_bound_mm=gauge.upper*1000))
    require(len(values)>1,'insufficient depth observations')
    return dict(max(values,key=lambda v:v['watch_peak_deg']),watch_n=len(values),
                watch_first_ms=values[0]['watch_peak_ms'],watch_last_ms=values[-1]['watch_peak_ms'],
                alarm_prev_deg=values[-2]['watch_peak_deg'] if alarm==end else None)


def focus(path,scene,row,mon,mode,changed):
    folder=path.parent.parent
    doc=load(path.with_name('review.json'))
    obs,cmd,req,state,wheels,mit,forces,effort,clock,mu,depth,yaw=stop.motion(path,doc)
    step,xy=FOCUS[row['site']]
    _,point,heading,_=doc['tasks'][step-1]
    require(point==xy,'wrong stop')
    out=dict(site=row['site'],kind=row['kind'],mode=mode,step=step,x=point[0],y=point[1],
             goal_deg=float(np.rad2deg(heading)),trace=row['trace'],reason=row['reason'],
             alarm_ms=mon['first_alarm'],review_ms=row['review_ms'])
    span=segment(obs[:,1],cmd,step)
    if span is None:return dict(out,observed=0)
    a,b=span
    ack=next((r['ms'] for r in doc['replies'] if r['index']==step-1 and r['accepted']),None)
    gp=geometric(doc,scene,depth,obs,[*point,heading],a,b)
    require(ack==(gp['arrival_ms'] if gp['arrival_ok'] else None),'arrival sign-off')
    details=scans(folder,scene,mon,obs,yaw,a,b)
    out.update(observed=1,zero_ms=a*20,until_ms=b*20,hold_ms=(b-a)*20,accepted_ms=ack,
               local_edits=int(np.sum(changed[a:b])),speed_at_zero=float(state[a,12]),
               **gp,**details,**angles(yaw,a,b,heading))
    return out


def score(root,d,rec,mode):
    row,agent,items=grade.job(root,d,rec)
    p=root.parent/row['source']
    folder=p.parent.parent
    mon=load(folder/'monitor.json')
    doc=load(p.with_name('review.json'))
    require(mon['monitor']==sha(folder/'monitor.npz') and mon['source']==sha(folder/'result.json')
            and mon['trace']==row['trace'] and mon['reason']==row['reason'],'monitor identity')
    review=next((e['ms'] for e in doc['events'] if e['status']=='REVIEW'),None)
    with np.load(p) as tr:
        zero=np.max(abs(tr['command']),axis=1)<=1.e-10
        windows=holds(tr['observations'][:,0],zero,tr['plant'][:,:7])
        require(review is None or zero[review//20:].all(),'command during review')
    row.update(mode=mode,provider=agent['provider'],route_hash=agent['route'],pictures=len(items),
               alarm_ms=mon['first_alarm'],monitor=mon['monitor'],peak_deg=max(w['peak_deg'] for w in windows),
               review_ms=review)
    return row,p,mon


def evaluate(root,d,rec,old):
    j=rec['result']['job']
    require(old['job']==j,'task join')
    site,kind=j[2:4]
    a,p,ma=score(BASE,d,old,'base')
    b,f,mb=score(root,d,rec['result'],'long')
    audit,episodes=check.compare(p,f,'long',kind)
    same_clock(a,b,audit['first'],d['horizon'])
    require((a['provider'],a['route_hash'])==(b['provider'],b['route_hash']),'different agent route')
    raw=brake.ex.old.folder(root,j)/kind/j[4]/(site+'-raw.npz')
    require(audit['raw']==rec['raw']==sha(raw) and audit['baseline']==a['trace'],'leg history')
    with np.load(raw) as z,np.load(f) as tr,np.load(f.parent.parent/'monitor.npz') as m:
        legs=tr['mit'][:,:12,0]
        before=z['leg'][160:]
        edits=settle_score.compare(legs,before,tr['command'],m['anchors'][80:,1].astype(bool))
        changed=(legs!=before).any(1)
    require(edits==audit['modified']==sum(ev['transition'] for ev in episodes),'handoff replay')
    result=dict(site=site,kind=kind,old_passed=a['passed'],passed=b['passed'],
                old_signed=a['signed'],signed=b['signed'],steps=b['steps'],reason=b['reason'],
                old_peak_deg=a['peak_deg'],peak_deg=b['peak_deg'],trace=b['trace'],
                end_ms=b['end_ms'],episodes=sum(ev['transition']>0 for ev in episodes),
                completion_delta=a['end_ms']-b['end_ms'] if a['complete'] and b['complete'] else None,**audit)
    print(site,kind,a['reason'],b['reason'],a['passed'],b['passed'],edits,flush=True)
    return result,(a,b),((p,ma,np.zeros(a['end_ms']//20,bool)),(f,mb,changed))


def aggregate(rows):
    return dict(count=len(rows),complete=sum(x['complete'] for x in rows),
                passed=sum(x['passed'] for x in rows),signed=sum(x['signed'] for x in rows),
                panels=sum(x['panels'] for x in rows),alarms=sum(x['alarm_ms'] is not None for x in rows),
                dynamic_strict=sum(x['strict500'] or 0 for x in rows),
                dynamic_n=sum(x['covered'] for x in rows),ticks=sum(x['end_ms']//20 for x in rows))


def summary(pairs,rows):
    return dict(base=aggregate(rows[::2]),long=aggregate(rows[1::2]),
                restored=sum(r['old_passed']<r['passed'] for r in pairs),
                lost=sum(r['old_passed']>r['passed'] for r in pairs),
                modified=sum(r['modified'] for r in pairs),
                blocked=sum(r['while_blocked'] for r in pairs),
                in_review=sum(r['while_review'] for r in pairs))


def report(root,out):
    d,spec=brake.inputs()
    require(load(root/'设计.json')==spec,'unfrozen input')
    sources={tuple(r['job']):r for r in load(BASE/'回执.json')}
    failures={(x['site'],x['kind']):x for x in load(brake.ex.HERE/'四项复核.json')['failures']}
    pairs=[];rows=[];stops=[]
    for j,rec in zip(spec['jobs'],load(root/'回执.json'),strict=True):
        require(rec['result']['job']==j,'job sequence')
        result,arms,artifacts=evaluate(root,d,rec,sources[tuple(j)])
        site,kind=j[2:4]
        expected=failures.get((site,kind))
        require(bool(expected)==(not arms[0]['passed']) and
                (not expected or expected['trace']==arms[0]['trace']),'failure roster')
        for row,(path,mon,changed) in zip(arms,artifacts,strict=True):
            st=focus(path,d['cfg']['maps'][site],row,mon,row['mode'],changed)
            if expected and row['mode']=='base':
                require(st['alarm_ms']==expected['motion_alarm_ms'] and
                        st['reason']==expected['reason'],'previous stop')
                if st['alarm_ms'] is not None:
                    require(abs(st['watch_peak_deg']-expected['bound_deg'])<1.e-9,'alarm bound')
                if st['arrival_ms'] is not None:
                    require(abs(st['arrival_bound_deg']-expected['padded_deg'])<1.e-9,'arrival bound')
            stops.append(st)
        pairs.append(result)
        rows.extend(arms)
    require(len(pairs)==12 and len(rows)==len(stops)==24,'scope')
    out.mkdir()
    prior.csv_out(out/'对照.csv',pairs)
    prior.csv_out(out/'轨迹.csv',rows)
    prior.csv_out(out/'停点.csv',stops)
    proof=dict(device=False,mode='long',ticks=12,baseline=brake.DESIGN,blend=brake.settle.BLEND,
               inputs=sha(root/'设计.json'),receipt=sha(root/'回执.json'),
               code={p.name:sha(p) for p in [Path(__file__),*(Path(m.__file__) for m in
                     (metrics,grade,check,settle_score,stop,brake))]},
               tables={p.name:sha(p) for p in sorted(out.glob('*.csv'))},**summary(pairs,rows))
    write(out/'回执.json',proof)


if __name__=='__main__':
    report(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
