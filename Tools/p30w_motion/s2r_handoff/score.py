"""Independently score dwell, time, receipts, pending inspections and the physical record."""
import sys,math,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from s2r_dispatch import audit
from s2r_dispatch.collate import csv_out,load,sha,require
from s2r_async import assess,ground_score as ground
from .routes import g,jobs
from .measure import settled


def verify_brake(row,z,h):
    c=h['clock']
    stage=c[:,10]
    cmd=z['command']
    t=c[:,0].astype(int)
    require(np.array_equal(t,np.arange(-160,len(cmd))*20),'clock')
    off=np.r_[np.ones(160,bool),abs(cmd).max(1)<=1e-10]
    eligible=(t>=-1600)&off
    require(not stage[~eligible].any(),'lock while moving')
    actual=z['mit'][:,-4:]
    expected=np.zeros(len(c))
    if row['rule']=='lock':expected[eligible]=10
    if row['rule']=='ramp':
        calm=(abs(c[:,5:9]).max(1)<=.15)&eligible
        for i,j in ground.spans(np.arange(len(c)),eligible):
            if j-i+1<5:continue
            hit=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(calm[i:j+1],5).all(1))
            if len(hit):
                a=i+hit[0]+4
                expected[a:j+1]=np.minimum(np.arange(1,j-a+2),10)
    require(np.array_equal(expected,stage),'activation mismatch')
    active=stage>0
    index=np.maximum.accumulate(np.where(active&~np.r_[False,active[:-1]],np.arange(len(c)),0))
    s=stage[160:]/10
    gate=off[160:]
    ref=np.where(active[:,None],c[index,1:5],0)[160:]
    np.testing.assert_array_equal(actual[gate,:,0],ref[gate])
    np.testing.assert_allclose(actual[gate,:,3],np.tile(8*s[gate,None],4),atol=1.e-12,rtol=0)
    kd=(1-s)*c[160:,9]+s*5
    np.testing.assert_allclose(actual[gate,:,4],np.tile(kd[gate,None],4),atol=1.e-12,rtol=0)
    return np.flatnonzero(active&~np.r_[False,active[:-1]])-160


def score(job):
    root,cam,spec,r=job
    folder=root/r['surface']/r['rule']/r['folder']
    base=folder/r['name']
    require(load(folder/'result.json')==r and all(r[k]==v for k,v in load(folder/'case.json').items()),'result')
    for f,field in [(base/'trace.npz','npz'),(base/'review.json','decision'),(folder/'async.npz','additional'),
                    (folder/'hold.npz','proof_sha'),(folder/'ranges.npz','ranges'),(folder/'panel.jsonl','panel')]:
        require(sha(f)==r[field],'sha '+str(f))
    key={k:r[k] for k in ('site','model','surface','rule','case')}
    layout=spec[r['site']]
    log=load(base/'review.json')
    events=log['events']
    props=[e for e in events if e['status']=='ACCEPTED']
    require(all(e['action_id']==r['graph']+':0:'+str(i) and e['index']==i for i,e in enumerate(props)),'identity')
    require(r['attempts']==(['TIMEOUT','OK'] if props else []),'provider')
    refused=next((e for e in events if e['status']=='REVIEW'),None)
    denied=refused['ms'] if refused else None
    with np.load(folder/'ranges.npz') as samples:
        signal=samples['samples']
        require(audit.tracecheck(signal,r['case']),'range')
        recent=signal[6:]
    with np.load(base/'trace.npz') as z,np.load(folder/'hold.npz') as h:
        ob=assess.decisions(z,folder,r['profile'],cam,r['case'])
        starts=verify_brake(r,z,h)
        geom=audit.check_geometry(layout,log,z)
        traj=z['plant']
        n=len(traj)
        cmd=z['command']
        active=abs(cmd).max(1)>1e-10
        torque=z['torques']
        v=h['peak_xy'][160:]
        w=h['peak_spin'][160:]
        tilt=h['max_tilt'][160:]
        q=np.vstack((z['warm'][-1],traj[:,:13]))
        stop=np.r_[False,settled(v,w)]
        require(len(recent)==len(q)==n+1 and r['ms']==n*20 and np.isfinite(traj).all()
                and np.array_equal(ob[:,10],recent[:-1,2]) and (ob[:,17]<=recent[:-1,5]).all(),'veto')
        require((v>=np.hypot(*q[1:,7:9].T)-1e-12).all() and
                (w>=np.linalg.norm(q[1:,10:13],axis=1)-1e-12).all(),'peaks')
        if denied is not None:
            require(all(e['status']=='REVIEW' and not e['permit'] and 'STOP' in e['effects']
                   and 'ALERT' in e['effects'] and e['index']==refused['index'] for e in events if e['ms']>=denied)
                   and not z['requested'][denied//20:].any() and not ob[denied//20:,17].any(),'post veto')
        if not props:require(r['fault']=='not_stopped' and not active.any() and denied==0,'startup')
        steps=[]
        done=[e for e in events if e['status'] in ('STEP_DONE','COMPLETED')]
        require(len(done)==len(log['replies'])==r['acks'],'ack count')
        for k,(e,ack) in enumerate(zip(done,log['replies'],strict=True)):
            t=e['ms']
            i=t//20
            station,xy,angle,inspection=log['tasks'][k]
            require(ack['accepted'] and k==ack['index'] and t==ack['ms'] and e['proof']=='fresh'
                and props[k]['action_id']==ack['id']==e['old_action'] and e['current_clear'] and recent[i,5]
                and t-e['range_ms']<=100 and e['range_ms']==recent[i,1] and geom[t]['goal']==[*xy,angle]
                and geom[t]['result']['safe_to_continue'],'receipt')
            samples=h['ms_'+str(t)]
            require(len(samples)==1001 and np.array_equal(samples[::40],q[i-25:i+1]),'ack samples')
            steps.append(dict(**key,ms=t,step=k,inspect=int(inspection),action=ack['id'],
                        **ground.check(samples,t,(xy,angle))))
        rest=[]
        require(len(log['restarts'])==sum('RESUME' in e['effects'] for e in events),'resumes')
        for a,t,b in log['restarts']:
            i=t//20
            e=next(x for x in events if x['ms']==t)
            match=(e['action_id']==props[e['index']]['action_id'] and 'RESUME' in e['effects']
                   and e['proof']=='relocalized' and geom[t]['result']['safe_to_continue']
                   and geom[t]['goal']==e['observation'])
            ok=bool(match and i>=125 and i<n and t-b>=2000 and ob[i-100:i+1,6].all()
                 and recent[i-100:i+1,5].all() and not ob[i-100:i+1,11].any())
            samples=h['ms_'+str(t)]
            require(len(samples)==5001 and np.array_equal(samples[::40],q[i-125:i+1]),'resume samples')
            rest.append(dict(**key,ms=t,onset=a,clear_ms=t-b,observed=int(ok),**ground.check(samples,t,None)))
        mixed=((h['mu']==.24).any(1)&(h['mu']==1.).any(1))[160:]
        progress=h['clock'][160:,10]
        launch=float(h['peak_xy'][135:160].max()*1000)
        dmax=float(h['clock'][160:,11].max())
    panels=[]
    journal=[json.loads(s) for s in (folder/'panel.jsonl').read_text().splitlines()]
    for c,image_sha in zip(log['checks'],r['lights'],strict=True):
        file=base/('station%d.png'%c['station'])
        with Image.open(file) as frame:classification=g.sim.gc.classify(frame)
        require(classification==c['expected']==c['predicted']=='normal' and sha(file)==image_sha,'light')
        action=c['action_id']
        step=next(i for i,p in enumerate(props) if p['action_id']==action)
        ledger=[v for v in journal if v.get('action')==action]
        accepted=step<len(steps)
        kinds=[v['kind'] for v in ledger]
        require((accepted and kinds==['normal','consumed'] and ledger[1]['ms']==steps[step]['ms']
                 and steps[step]['inspect']) or (not accepted and kinds==['normal'] and step==len(steps)
                 and denied is not None and c['ms']<=denied),'inspection receipt')
        panels.append(dict(**key,ms=c['ms'],station=c['station'],step=step,accepted=int(accepted),
                           label=classification,action=action,image_sha=image_sha))
    segments=[]
    for i,j in ground.spans(np.arange(n),~active):
        if not i:continue
        end=j+1
        tick=np.flatnonzero(stop[i+25:end+1])+i+25
        first=int(tick[0]) if len(tick) else None
        ref=np.flatnonzero(progress[i:end])
        segments.append(dict(**key,at_ms=i*20,end_ms=end*20,zero_ms=(end-i)*20,
            first_anchor_ms=int(ref[0])*20 if len(ref) else None,
            lock_ms=(progress[i:end]>0).sum()*20,confirm_ms=(first-i)*20 if first else None,
            break_after=int(not stop[first:end+1].all()) if first else None,
            peak_nm=torque[i:end,0].max(),over_steps=int(torque[i:end,2].sum()),
            still_drift_mm=float(np.linalg.norm(q[first:end+1,:2]-q[first,:2],axis=1).max()*1000) if first else None,
            excursion_mm=float(np.linalg.norm(q[i:end+1,:2]-q[i,:2],axis=1).max()*1000)))
    veto=np.flatnonzero((ob[:-1,17]==1)&(ob[1:,17]==0))+1
    at=int(veto[0]) if len(veto) else None
    zero=confirm=drift=entry=hold_motion=None
    if at is not None:
        left=np.flatnonzero(ob[at:,17])
        end=at+int(left[0]) if len(left) else n
        first=np.flatnonzero(~active[at:end])
        zero=int(first[0])*20 if len(first) else None
        ix=np.flatnonzero(stop[at+25:end+1])+at+25
        entry=float(np.hypot(*q[at,7:9])*1000)
        drift=float(np.linalg.norm(q[at:end+1,:2]-q[at,:2],axis=1).max()*1000)
        if len(ix):
            start=int(ix[0])
            confirm=(start-at)*20
            hold_motion=float(np.linalg.norm(q[start:end+1,:2]-q[start,:2],axis=1).max()*1000)
    points=sum(x['accepted'] for x in panels)
    success=(r['outcome']=='COMPLETED' and r['end']=='complete' and denied is None and len(steps)==r['n']
               and len(rest)==1 and points==3 and len(panels)==3)
    invalid=sum(not x['strict'] for x in steps)+sum(not x['strict'] or not x['observed'] for x in rest)
    clearance=audit.lower(layout,q[:,:2])
    quality=(not invalid and not log['hit'] and not log['issue'] and not log['unqualified']
            and clearance>=.67 and stop[-1] and not active[-1] and not torque[:,2].any())
    fail=(r['end']=='expired' and denied is not None and r['case']=='gpt' and bool(props) and at is not None)
    geo=geom[denied]['result'] if denied in geom else {}
    row=dict(**key,started=int(active.any()),reason=r['end'],fault=r['fault'],start_mm_s=launch,
        end_ms=n*20,review_ms=denied,photos=len(panels),points=points,tasks=r['n'],acks=len(steps),resumes=len(rest),
        bad=invalid,returned=int(success),strict=int(success and quality),loss_ok=int(fail and quality),
        final_stable=int(stop[-1]),min_clearance_m=clearance,max_tilt_deg=tilt.max(),blend_frames=int(mixed.sum()),
        peak_nm=torque[:,0].max(),over_steps=int(torque[:,2].sum()),reference_error_rad=dmax,
        transitions=len(segments),anchors=int((starts>=0).sum()),max_wait_mm=max((a['still_drift_mm'] or 0 for a in segments),default=None),
        veto_ms=20*at if at else None,entry_mm_s=entry,zero_ms=zero,settled_ms=confirm,stop_mm=drift,wait_mm=hold_motion,
        rejected_deg=geo.get('error_deg'),pad_deg=geo.get('yaw_pad_deg'),trace=r['npz'])
    return row,steps,rest,panels,segments


def main(root,cam):
    g.d.offline()
    design=load(root/'冻结.json')
    for f,k in design['files'].items():require(sha(g.ROOT/f)==k,f)
    records=load(root/'运行.json')
    matrix=[(r['site'],r['surface'],r['model'],r['rule'],r['case']) for r in records]
    require(matrix==list(jobs())==list(map(tuple,design['grid'])) and sha(root/'地图.json')==design['layout'],'matrix')
    sites=load(root/'地图.json')
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(score,[(root,cam,sites,r) for r in records]))
    for k,(name,part) in enumerate(zip(('任务','到位','恢复','点检','切换'),zip(*rows),strict=True)):
        data=list(part) if not k else [cell for group in part for cell in group]
        csv_out(root/(name+'.csv'),data)
        print(name,len(data))


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
