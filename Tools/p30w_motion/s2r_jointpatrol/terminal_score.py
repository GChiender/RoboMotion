"""Depth, motion, panel pixels and acknowledgements replay from archived simulation only."""
from pathlib import Path
import sys,json,math
import numpy as np
from PIL import Image
from s2r_jointloop import land
from s2r_coasting import inspect_stop as stop
from s2r_crossing.experiment import sha,load,write,require
from s2r_sweep.clock_review import table
from s2r_earlystop import coast_data,inspection,panel
from .terminal import window,drift,degrees,relative,absolute,consumed


ROOT=Path(__file__).resolve().parents[3]
LAB=ROOT/'unit_tests/task_p30w_s2r_jointpatrol'
WORK=LAB/'terminal'
PIN='8fceb5a35facae4865b87c95aed8d0bc794019b7bc8fd426cbf4ddbc84aa2f4c'


def jobs():
    p=WORK/'primary.json'
    require(sha(p)==PIN,'selected failures')
    cases=load(p)
    require(len(cases)==3 and len({r['site'] for r in cases})==3,'failure matrix')
    for r in cases:
        require(all(sha(ROOT/k)==v for k,v in r['files'].items()),'primary evidence')
        yield 'failure',r,ROOT/r['source']
    for r in cases:
        batch='guard_clear_forecast' if r['site']=='V905' else 'guard_empty_clear_forecast'
        folder=LAB/'main'/r['group']/batch
        p,=folder.rglob(r['site']+'_sr9_flat_clean/trace.npz')
        yield 'clear',dict(r,batch=batch,reason='complete'),p
    old=LAB.parent/'task_p30w_s2r_earlystop/main/短段/early_forecast'
    p,=old.rglob('V905_sr9_flat_clean/trace.npz')
    yield 'legacy',dict(group='短段',site='V905',batch='early_forecast',reason='complete'),p


def tie(path,entry,kind,doc,base):
    folder=path.parent.parent
    case=load(folder/'case.json')
    ledger=folder/'panel.jsonl'
    notes=[json.loads(line) for line in ledger.read_text().splitlines()]
    require(notes[0]==dict(kind='started',version=1) and case['decision']==sha(path.with_name('review.json'))
            and case['npz']==sha(path) and case['panel']==sha(ledger),'case binding')
    photos=sorted(path.parent.glob('station*.png'))
    require([sha(p) for p in photos]==case['lights'] and len(photos)==len(doc['checks'])==3,'station count')
    seen=inspection.Reader(True)
    result=[]
    pos=1
    for i,(shot,event) in enumerate(zip(photos,doc['checks']),1):
        tag=event['action_id']
        index=int(tag.split(':')[-1])
        require(event['station']==i and doc['tasks'][index][3] and doc['tasks'][index][0]==i-1,'inspection action')
        with Image.open(shot) as frame:
            if kind=='legacy':
                seed=1000+int(entry['site'][1:])*7+i-1
                ref=panel.original('normal',seed)
                vote=panel.baseline(frame)
            else:
                seed=9620000+int(entry['site'][1:])*100+i
                require(seed==event['fixture_seed'] and event['variant']=='clean','fixture')
                ref=panel.make('normal',seed,'clean',i,True)
                vote=seen.vote(frame)
            require(ref.tobytes()==frame.tobytes() and vote==event['predicted']==event['expected']=='normal','pixels')
        t=event['ms']
        require(notes[pos]==dict(kind=vote,action=tag,step=index,ms=t),'photo record')
        pos+=1
        ack=consumed(tag,index,t,doc['replies'])
        if ack is not None:
            require(notes[pos]==dict(kind='consumed',action=tag,step=index,ms=ack),'consumption record')
            pos+=1
        else:
            require(not any(r['id']==tag for r in doc['replies']) and
                    any(e['ms']>=t and e['status']=='REVIEW' and not e['permit'] for e in doc['events']),'missing review')
        result.append(dict(base,step=index+1,station=i,capture_ms=t,receipt_ms=ack,vote=vote,
                           pending=int(ack is None),action=tag,seed=seed,image=sha(shot)))
    require(pos==len(notes),'unmatched records')
    return result


def geometry(base,doc,scene,obs,depth,yaw,state,a,b):
    gate=land.GeometryGate(scene)
    first=base['target_step']-1
    goals=doc['tasks']
    require(len(depth)==len(doc['geometry']),'frame count')
    previous=next(e for e in reversed(doc['replies']) if e['ms']<a*20 and e['accepted'])
    fits=[]
    for i,x in enumerate(doc['geometry']):
        t=x['ms']
        if t!=previous['ms'] and not a*20<=t<=b*20:continue
        event,=[e for e in doc['events'] if e['ms']==t]
        n=event['requested']
        _,goal,h,inspect=goals[n]
        k=t//20;j=k-5
        require(x['goal']==[*goal,h] and np.allclose(x['prior'],obs[j,2:5],atol=1e-12,rtol=0),'geometry stamp')
        result=gate.check(t,dict(stamp_ms=t-100,depth_mm=depth[i],calibration=land.CALIBRATION),x['prior'],x['goal'])
        require(result==x['result'] and result['age_ms']==100 and not result['conflict'],'geometry fit')
        reason=absolute(result['error_m']*1000,result['position_pad_m']*1000,result['error_deg'],result['yaw_pad_deg'])
        ack=[r for r in doc['replies'] if r['ms']==t and r['index']==n and r['accepted']]
        require(bool(ack)==event['done']==result['allow']==(reason=='ok'),'absolute gate')
        if not ack:require(event['status']=='REVIEW' and event['local_fault']=='geometry_outside_arrival','missed veto')
        phase='previous' if t<a*20 else 'arrival' if n==first else 'inspection'
        if phase=='inspection':require(inspect and n==first+1,'unexpected motion')
        fits.append(dict(base,step=n+1,phase=phase,capture_ms=t-100,decision_ms=t,
             target_rad=h,target_x=goal[0],target_y=goal[1],
             true_deg=degrees(yaw[j]-h),estimated_deg=degrees(obs[j,4]-h),decision_true_deg=degrees(yaw[k]-h),
             true_mm=1000*math.dist(state[j,:2],goal),fitted_mm=1000*result['error_m'],
             pad_mm=1000*result['position_pad_m'],bound_mm=1000*(result['error_m']+result['position_pad_m']),
             signed_fit_deg=degrees(result['yaw_rad']-h),error_deg=result['error_deg'],pad_deg=result['yaw_pad_deg'],
             bound_deg=result['error_deg']+result['yaw_pad_deg'],accepted=int(bool(ack)),gate=reason,
             action=ack[0]['id'] if ack else event['action_id']))
    require(fits and fits[0]['phase']=='previous','previous arrival')
    return fits


def monitor(base,folder,scene,mon,obs,state,yaw,a,b):
    """Use the real scan sequence and clock, with two uncertainty terms in the relative bound."""
    with np.load(folder/'monitor.npz') as z:
        ticks=z['ticks'][160:];stamps=z['stamps'];depth=z['depth']
    require(ticks[a-1,1]==0 and np.all(ticks[a:b,1]==1) and
            np.array_equal(ticks[a:b,0],obs[a:b,0]+20),'hold ticks')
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
                require(stamp==t-100 and np.allclose(prior,obs[int(stamp)//20,2:5],rtol=0,atol=1e-12),'monitor clock')
                frame=dict(stamp_ms=t-100,calibration=stop.matrix.optics.CAL,depth_mm=depth[i])
                pair=stop.watch.observe(t,gate,frame,prior)
            veto=gauge.update(t,True,pair)
            require(veto==(mon['alarm'] if t==alarm else None),'independent watch veto')
            if pair is None:continue
            stamp,_,fit=pair
            if not values:anchor=fit
            bounds=relative(anchor['yaw_rad'],fit['yaw_rad'],anchor['yaw_pad_deg'],fit['yaw_pad_deg'])
            require(abs(bounds['bound_deg']-gauge.yaw)<1.e-9,'angular uncertainty')
            u=stamp//20
            values.append(dict(base,anchor_ms=start,capture_ms=stamp,decision_ms=t,
                true_deg=degrees(yaw[u]-yaw[a+1]),true_mm=1000*math.dist(state[u,:2],state[a+1,:2]),
                anchor_pad_deg=anchor['yaw_pad_deg'],pad_deg=fit['yaw_pad_deg'],
                shift_mm=1000*gauge.distance,bound_mm=1000*gauge.upper,alarm=veto,**bounds))
    require(len(values)>1,'missing watch history')
    return values


def brake_info(base,p,a,b,obs,doc):
    if base['arm']=='legacy':return dict(transition=None)
    s=base['site'];n=base['target_step']-1
    area=next(path for path in p.parents if path.name=='lookout')
    correction=area/(s+'-correction.npz')
    raw=area/(s+'-raw.npz')
    group=next(q for q in p.parents if q.name in ('旧图','新图'))
    receipt,=[r for r in load(group/'回执.json') if r['episode'][:2]==[base['batch'],s]]
    require(receipt['updates']==sha(correction) and receipt['raw']==sha(raw)
            and receipt['rec']['record']['record']['trace']==sha(p),'job hashes')
    f=p.parent.parent
    row=dict(site=s,trace=base['trace'],log=sha(p.with_name('review.json')),
             monitor=sha(f/'monitor.npz'),peaks=sha(f/'hold.npz'))
    _,changed,chosen,_,_=coast_data.decode(p,row,sha(raw),'split')
    goal=doc['tasks'][n];start=doc['tasks'][n-1][1]
    coords=[*goal[1],goal[2],*start]
    with np.load(correction) as z:updates=z['updates']
    with np.load(raw) as z:gz=z['gz'][a+160]
    matched=updates[np.all(abs(updates[:,2:7]-coords)<=1e-10,axis=1)]
    require(len(matched)>0,'missing approach')
    return dict(transition=chosen.get(a),gz_rad_s=gz,edits=int(changed[a:b].sum()),
                incoming_updates=len(matched),incoming_edits=int(np.sum((matched[:,7:10]!=matched[:,10:]).any(axis=1))))


def summarize(kind,r,p,targets):
    site=r['site'];batch=r['batch'];folder=p.parent.parent
    doc=load(p.with_name('review.json'))
    meta=load(next(x for x in p.parents if x.name==r['group'])/'设计.json')
    require(meta['device'] is False and doc['reason']==r['reason'] and site==doc['layout'],'source')
    scene=meta['cases'][batch]['cfg']['maps'][site]
    mon=load(folder/'monitor.json')
    require(mon['trace']==sha(p) and mon['monitor']==sha(folder/'monitor.npz') and mon['source']==sha(folder/'result.json')
            and mon['reason']==doc['reason'],'monitor evidence')
    obs,cmd,req,state,_,_,_,_,_,_,depth,yaw=stop.motion(p,doc)
    target=None if kind=='failure' else targets[site][0]
    a,b=window(cmd,obs[:,1],target)
    n=int(obs[a,1])
    goal=doc['tasks'][n]
    require(not goal[3] and not cmd[a:b].any() and not req[a:b].any(),'hold command')
    if kind=='failure':targets[site]=(n+1,goal)
    require((n+1,goal)==targets[site],'target identity')
    base=dict(site=site,arm=kind,batch=batch,target_step=n+1,trace=sha(p))
    fits=geometry(base,doc,scene,obs,depth,yaw,state,a,b)
    photos=tie(p,r,kind,doc,base)
    watches=monitor(base,folder,scene,mon,obs,state,yaw,a,b)
    brake=brake_info(base,p,a,b,obs,doc)
    arrival=next((row for row in fits if row['phase']=='arrival'),None)
    inspection=next((row for row in fits if row['phase']=='inspection'),None)
    review=next((e for e in doc['events'] if e['status']=='REVIEW'),None)
    first=arrival['decision_ms']//20 if arrival else a
    last=inspection['decision_ms']//20 if inspection else review['ms']//20 if review else b
    d=drift(yaw,first,last)
    still=[x for x in photos if a*20<=x['capture_ms']<b*20]
    require(len(still)==int(inspection is not None),'photo in hold')
    if still:
        shot=still[0]
        require(arrival and arrival['accepted'] and shot['step']==n+2 and
                arrival['decision_ms']<shot['capture_ms']<inspection['decision_ms'] and
                bool(inspection['accepted'])==bool(shot['receipt_ms']) and
                inspection['action']==shot['action'],'station sequence')
    if kind=='failure':
        require(review and review['local_fault']==doc['reason'] and not review['permit'] and
                all(not e['permit'] for e in doc['events'] if e['ms']>=review['ms']),'review clock')
        if doc['reason']=='geometry_outside_arrival':
            require(mon['first_alarm'] is None and inspection['gate']=='angle_pad'
                    and inspection['decision_ms']==review['ms'] and still[0]['pending'],'absolute failure')
        else:
            require(not arrival and not still and mon['alarm']=='rotation' and
                    mon['first_alarm']==review['ms']==watches[-1]['decision_ms'],'relative failure')
    best=max(watches,key=lambda v:v['bound_deg'])
    target_yaw=goal[2]
    flags={v['decision_ms']:v['phase'] for v in fits}
    flags.update({v['capture_ms']:'photo' for v in still})
    flags[a*20]='command_zero'
    if mon['first_alarm']:flags[mon['first_alarm']]='watch_veto'
    for v in fits:
        if v['phase']!='previous':flags[v['capture_ms']]=v['phase']+'_frame'
    timeline=[]
    for t in range(a,b+1):
        timeline.append(dict(base,ms=t*20,elapsed_ms=(t-a)*20,event=flags.get(t*20),
              true_goal_deg=degrees(yaw[t]-target_yaw),true_from_zero_deg=degrees(yaw[t]-yaw[a]),
              true_mm=1000*math.dist(state[t,:2],goal[1]),est_goal_deg=degrees(obs[t,4]-target_yaw) if t<b else None,
              requested_zero=int(not req[t].any()) if t<b else None,command_zero=int(not cmd[t].any()) if t<b else None))
    result=dict(base,reason=doc['reason'],source=str(p.relative_to(ROOT)),zero_ms=a*20,until_ms=b*20,
        accepted_steps=len([v for v in doc['replies'] if v['accepted']]),total_steps=len(doc['tasks']),
        arrival_ms=arrival['decision_ms'] if arrival else None,
        arrival_bound_deg=arrival['bound_deg'] if arrival else None,inspection_ms=inspection['decision_ms'] if inspection else None,
        inspection_bound_deg=inspection['bound_deg'] if inspection else None,photo_here=int(bool(still)),
        photo3_ms=photos[-1]['capture_ms'],photo3_signed_ms=photos[-1]['receipt_ms'],
        review_ms=review['ms'] if review else None,watch_count=len(watches),watch_peak_deg=best['bound_deg'],
        watch_ms=best['decision_ms'],watch_prev_deg=watches[-2]['bound_deg'] if mon['first_alarm'] else None,
        drift_start_ms=first*20,drift_end_ms=last*20,true_start_deg=degrees(yaw[first]-target_yaw),
        true_end_deg=degrees(yaw[last]-target_yaw),**d,**brake)
    return result,fits,photos,watches,timeline


def report(destination):
    supplement=WORK/'supplement.json'
    require(sha(supplement)=='30914c94dc86e156f57c1b88561f6d8c2112bb398032e2d22b049b9b11e37ce8' and
            all(sha(ROOT/k)==v for k,v in load(supplement).items()),'control hashes')
    targets={}
    records=[summarize(*job,targets) for job in jobs()]
    rows=[v[0] for v in records]
    require(len(rows)==7 and len(targets)==3,'cases')
    destination.mkdir()
    counts={}
    for i,name in enumerate(('站点','到点几何','照片签收','驻停监视','逐拍姿态')):
        data=rows if i==0 else [e for r in records for e in r[i]]
        counts[name]=len(data)
        table(destination,name,data)
    result=dict(device=False,new_simulation=False,primary=PIN,controls=sha(supplement),counts=counts,
       motion_failures=[dict(site=v['site'],step=v['target_step'],reason=v['reason'],signed=v['accepted_steps'],
          photo_pending=v['photo3_signed_ms'] is None,review_ms=v['review_ms']) for v in rows if v['arm']=='failure'],
       receipts={g:sha(LAB/'main'/g/'回执.json') for g in ['新图','旧图']},
       tables={p.name:sha(p) for p in sorted(destination.glob('*.csv'))})
    write(destination/'摘要.json',result)
    print(counts,result['motion_failures'])


if __name__=='__main__':report(Path(sys.argv[1]))
