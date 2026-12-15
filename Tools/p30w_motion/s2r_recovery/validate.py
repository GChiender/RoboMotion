"""Reconstruct sensor timelines, signed steps, causes of stopping and motion independently."""
import sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from unittest.mock import patch
import numpy as np
from PIL import Image
from s2r_dispatch import audit as old
from s2r_async import assess,ground_score
from s2r_frontier import transfer_score as ts
from s2r_arrival import evaluate
from s2r_rgb.inputs import require,sha
from s2r_mission.branch import csv_out,m
from . import simulate as sim
MS=sim.MS

def range_check(samples):
    if samples.ndim!=2 or samples.shape[1]!=6:return False
    t,stamp,raw,prev,hit,ok=samples.T
    if not np.all(np.diff(t)==20) or not np.isin(samples[:,2:],[0,1]).all():return False
    sampled=t%40==0
    made=t[sampled]
    sent=made+np.where(made%80==0,60,20)
    j=sent.searchsorted(t,'right')-1
    last=np.where(j<0,-999,made[j])
    known=np.where(j<0,0,raw[sampled][j])
    veto=np.isin(t,sent[raw[sampled]==0])
    return bool(np.array_equal(stamp,last) and np.array_equal(prev,known) and
        np.array_equal(veto,hit) and np.array_equal((known==1)&~veto&(t-stamp<=100),ok))

@lru_cache(maxsize=1)
def arrivals():
    return sim.jsonl(sim.CAM/'gpu.jsonl')

def video(f,z,item,ob):
    with np.load(f/'async.npz') as a:frames=a['capture']
    hints=[]
    if item['mode']=='alert':
        for i,t,stamp,ready,left,right,n in frames:
            row=arrivals()[i+1]
            start=ready-math.ceil((row['done']-max(row['due']))*4/5)
            for k,v in enumerate((left,right)):
                if v==1:hints.append([i,start+math.ceil((row['first'][k]-max(row['due']))*4/5)])
    require(hints==item['cue'],'tip clock')
    k=np.arange(len(ob))
    seen=np.zeros(len(k),bool)
    for i,u in hints:
        a,b=(u+20*MS-1)//(20*MS),(frames[i,3]+20*MS-1)//(20*MS)
        if a<len(seen):seen[a]=True
        require(not ob[a:b+1,17].any(),'pending tip')
    require(np.array_equal(seen,ob[:,12]),'lost or imaginary tip')
    return frames

def stops(site,log,ob,body,cmd,req,scans,h):
    start=log['start']
    require(start is not None,'no motion challenge')
    i=start//20
    # Score the simulated obstacle from the recorded plant, never from the sensor verdict.
    x,y,a=log['origin']
    require(np.allclose(body[i,:2],[x,y],atol=1e-10,rtol=0),'origin')
    phase=site.startswith('K')
    phase_delay=20*((int(site[1:])-201)%5) if phase else 0
    ages=np.arange(0,5500+phase_delay,20)
    idx=i+ages//20
    require(idx[-1]<len(ob),'truncated encounter')
    direction=1 if int(site[1:])%2 else -1
    local=ages-phase_delay
    lead=720 if phase and int(site[1:])>=209 else 1100
    lat=direction*np.where(local<3300,1,-1)*((local%3300)-lead)*(.001 if phase else .0008)
    r=(105+10*((int(site[1:])-1)%4))/100
    dx=x+r*math.cos(a)-lat*math.sin(a)-body[idx,0]
    dy=y+r*math.sin(a)+lat*math.cos(a)-body[idx,1]
    angle=ground_score.yaw(body[idx])
    forward=dx*np.cos(angle)+dy*np.sin(angle)
    lateral=-dx*np.sin(angle)+dy*np.cos(angle)
    present=(local>=0)&((local<2200)|(local>=3300))
    zone=present&(np.round(forward,2)>=-.4)&(np.round(forward,2)<=1.9)&(np.round(abs(lateral),2)<=.84)
    require(np.all(scans[idx[zone],2]==0),'raw corridor')
    first=idx[zone][0]
    second=idx[zone&(local>=3300)][0]
    end=idx[zone][-1]
    reject=i+int(np.flatnonzero(~ob[i:,17].astype(bool))[0])
    resume=next((r[1]//20 for r in log['restarts'] if r[1]>=start),len(cmd))
    require(not ob[reject:resume,17].any() and not req[reject:resume].any(),'unexpected resume')
    require(resume>end and not ob[second:end+1,17].any(),'occupied recovery')
    zero=reject+int(np.flatnonzero(~cmd[reject:resume].any(1))[0])
    # Require the whole 500 ms interval bounded at 0.5 ms resolution.
    good=(h['peak_xy'][160:]<=.01)&(h['peak_spin'][160:]<=.05)
    full=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(good[reject:resume],25).all(axis=1))
    stable=reject+int(full[0])+25 if len(full) else None
    far=lambda j:float(1000*np.max(np.linalg.norm(body[j:resume+1,:2]-body[j,:2],axis=1)))
    minimum=float(min(np.hypot(dx[present],dy[present])))
    stop=dict(start=start,appearance=start+phase_delay,entry=int(first*20),again=int(second*20),leave=int(end*20),
          deny=int(reject*20),delay_ms=int((reject-first)*20),zero_ms=int((zero-first)*20),
          stable_ms=None if stable is None else int((stable-first)*20),
          after_entry_mm=far(first),after_deny_mm=far(reject),velocity_mps=float(np.linalg.norm(body[first,7:9])),
          center_min_m=minimum,occupied_permits=int(ob[idx[zone],17].sum()),
          cause='tip' if ob[reject,12] else 'rgb' if ob[reject,11] else 'range',
          resumed=int(resume<len(cmd)),resume_ms=resume*20 if resume<len(cmd) else None)
    events=[dict(t=int(k*20),offset=int((k-i)*20),occupied=int(zone[k-i]) if k-i<len(zone) else 0,
         raw_clear=int(scans[k,2]),observed_clear=int(ob[k,10]),permit=int(ob[k,17]),rgb_block=int(ob[k,11]),
         tip=int(ob[k,12]),request=float(np.linalg.norm(req[k,:2])),command=float(np.linalg.norm(cmd[k,:2])),
         velocity=float(np.linalg.norm(body[k,7:9])),yaw_speed=float(body[k,12]),
         mm=float(1000*np.linalg.norm(body[k,:2]-body[first,:2]))) for k in range(i,min(resume+1,i+501,len(ob)))]
    return stop,events

def acknowledgements(log):
    results=[]
    for ack in log['replies']:
        if ack['accepted'] is True:results.append(ack)
        else:
            require(ack==log['replies'][-1] and ack['accepted'] is False and ack['index']==len(results)
                and any(e['ms']==ack['ms'] and e['status']=='REVIEW' for e in log['events']),'unmatched refusal')
    return results

def tickets(s,log,z,body,r,p,ob,scans,h):
    fit=old.check_geometry(s,log,z)
    accepted=[e for e in log['events'] if e['status']=='ACCEPTED']
    steps=[e for e in log['events'] if e['status'] in ('STEP_DONE','COMPLETED')]
    checks=[]
    for k,(ack,event) in enumerate(zip(acknowledgements(log),steps,strict=True)):
        t=ack['ms'];i=t//20
        _,goal,heading,inspect=log['tasks'][k]
        require(ack['index']==k and ack['accepted'] and ack['id']==accepted[k]['action_id']==event['old_action']
            and t==event['ms'] and event['proof']=='fresh' and event['current_clear'] and scans[i,5] and
            event['range_ms']==scans[i,1] and 0<=t-scans[i,1]<=100 and
            fit[t]['result']['safe_to_continue'] and fit[t]['goal']==[*goal,heading],'binding')
        block=h['ms_'+str(t)]
        require(len(block)==1001 and np.array_equal(block[::40],body[i-25:i+1]),'ack physics')
        checks.append(dict(k=k,t=t,inspect=int(inspect),**ground_score.check(block,t,(goal,heading))))
    resets=[]
    for onset,t,b in log['restarts']:
        i=t//20
        ev=next(e for e in log['events'] if e['ms']==t)
        block=h['ms_'+str(t)]
        require(len(block)==5001 and np.array_equal(block[::40],body[i-125:i+1]),'resume physics')
        require(ev['proof']=='relocalized' and 'RESUME' in ev['effects'] and t-b>=2000 and
            fit[t]['result']['safe_to_continue'] and scans[i-100:i+1,5].all() and
            not ob[i-100:i+1,11].any() and ob[i-100:i+1,6].all(),'recovery')
        resets.append(ground_score.check(block,t,None)['strict'])
    require(len(resets)==sum('RESUME' in e['effects'] for e in log['events']),'restart count')
    photos=[]
    for c,key in zip(log['checks'],r['lights'],strict=True):
        path=p/('station%d.png'%c['station'])
        with Image.open(path) as image:label=sim.route.sim.gc.classify(image)
        require(sha(path)==key and label==c['expected']==c['predicted']=='normal','capture')
        ok=any(a['id']==c['action_id'] and a['ms']>=c['ms'] and a['accepted'] for a in log['replies'])
        photos.append(dict(station=c['station'],t=c['ms'],signed=int(ok),sha256=key))
    return checks,resets,photos

def audit(job):
    root,model,plan,site,mode=job
    maps=plan['maps'];spec=maps[site];rig=sim.design(site)
    from . import edge
    folder=edge.folder(root,mode)
    item=m.load(folder/(site+'.json'))
    require(item['rig']==rig and item['site']==site and item['mode']==('alert' if mode=='wide' else mode),'scenario')
    task=item['item'];rec=task['item']
    sub=folder/'sync100/late'
    require(rec==m.load(sub/f'{site}_sr9_normal.json') and task['policy_log']==sha(folder/(site+'.npz')),'policy')
    f=sub/'45/normal'/rec['entry']['row']['folder']
    r=m.load(f/'result.json');p=f/r['name'];log=m.load(p/'review.json')
    require(r['map_sha']==spec['hash'] and r['mode']==rig['provider'] and r['surface']=='DW' and
            r['profile']=='goal' and r['model']=='sr9' and r['attempts']==(['OK'] if r['mode']=='gpt' else ['TIMEOUT','OK']),'identity')
    require([list(x) for x in sim.route.sim.gc.plan(spec)[1]]==log['tasks'],'plan')
    for name,k in [(p/'trace.npz','npz'),(p/'review.json','decision'),(f/'async.npz','additional'),
                   (f/'ranges.npz','ranges'),(f/'hold.npz','proof_sha'),(f/'panel.jsonl','panel')]:
        require(sha(name)==r[k],'hash '+k)
    with np.load(f/'ranges.npz') as z:raw=z['samples']
    require(old.tracecheck(raw,'normal') if mode=='instant' else range_check(raw),'queue mismatch')
    recent=raw[6:]
    with np.load(p/'trace.npz') as z,np.load(f/'hold.npz') as h,np.load(folder/(site+'.npz')) as w:
        ob=assess.decisions(z,f,'goal',sim.CAM,'normal')
        body=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        require(np.isfinite(z['plant']).all() and z['plant'].shape==(len(ob),45)
            and np.isfinite(z['torques']).all() and not log['issue'] and not log['hit'] and not log['unqualified'],'plant')
        cmd=z['command'];req=z['requested'];n=len(ob)
        require(np.array_equal(ob[:,10],recent[:-1,2 if mode=='instant' else 5]) and
            (ob[:,17]<=recent[:-1,5]).all() and r['ms']==20*n,'future range')
        video(f,z,item,ob)
        log['initial_xy']=spec['start']
        with patch.object(ts.c,'Terminal',ts.gate.factory(plan['model']['margin'])):
            ts.policy.replay(ob,req,log,w['log'],w['choices'],model)
        checks,resets,photos=tickets(spec,log,z,body,r,p,ob,recent,h)
        stop,events=stops(site,log,ob,body,cmd,req,recent,h)
        stable=bool((h['peak_xy'][-25:]<=.01).all() and (h['peak_spin'][-25:]<=.05).all())
        ref='queued' if site.startswith('K') else 'instant'
        if root.name=='净空':
            prior=root.parent/'相位/alert/sync100/late/45/normal'/rec['entry']['row']['folder']
            past=prior/m.load(prior/'result.json')['name']
            onset,release,since=log['restarts'][0]
            earlier=m.load(past/'review.json')
            pivot=min(release,next((v['ms'] for v in earlier['events'] if v['status']=='REVIEW'),release))
            with np.load(past/'trace.npz') as a:
                require(all(np.array_equal(a[k][:pivot//20],z[k][:pivot//20]) for k in ('warm','requested','command','plant','mit','torques')),'history')
            submitted=[a for a in m.load(folder/(site+'-samples.json')) if a['submitted']]
            sent=[a for a in log['events'] if 'new_clear_observation_ms' in a]
            for sample,ev in zip(submitted,sent,strict=True):
                t=sample['t'];i=t//20
                require(t==ev['ms']==ev['new_clear_observation_ms']==sample['now'] and sample['prior'] is None
                  and ev['status']=='HOLD' and not ev['permit'] and ev['reason']=='wait_clear' and 100<=t-sample['since']<200
                  and sample['stamp']==recent[i,1] and ob[i,8]==sample['since'] and sample['age']==ob[i,16]<=230
                  and ob[i-5:i+1,6].all() and not ob[i-5:i+1,11].any() and recent[i-5:i+1,5].all(),'first observation')
            j=release//20
            require(release-onset<8000 and release-since>=2000 and not ob[onset//20:j,17].any()
                and (ob[j-100:j,8]==since).all() and recent[j-100:j+1,2].all(),'restarted too soon')
            stop.update(submissions=len(sent),after_second=sum(v['ms']>=stop['again'] for v in sent),
                local_clear_ms=release-since,hold_ms=release-onset,old_outcome=earlier['reason'],unchanged_until=pivot)
        elif mode!=ref:
            base=m.load(root/ref/(site+'.json'))['item']['item']['entry']['row']
            prior=root/ref/'sync100/late/45/normal'/base['folder']
            past=prior/m.load(prior/'result.json')['name']
            lead=stop['start']//20
            with np.load(past/'trace.npz') as data:
                require(all(np.array_equal(data[k][:lead],z[k][:lead]) for k in ('warm','command','mit','plant','requested')),'prefix')
    complete=log['reason']=='complete' and r['outcome']=='COMPLETED'
    signed=sum(x['signed'] for x in photos)
    passed=complete and len(checks)==len(log['tasks']) and signed==3 and all(k['strict'] for k in checks) and stable and resets==[1]
    ids=dict(group=root.name,site=site,mode=mode)
    row=dict(**ids,**rig,**stop,steps=len(checks),tasks=len(log['tasks']),signed=signed,
        reason=log['reason'],rejected=len(log['replies'])-len(checks),stable=int(stable),strict=int(passed),no_occupied_permit=int(passed and not stop['occupied_permits']),
        home_mm=float(np.linalg.norm(body[-1,:2]-spec['start'])*1000),end_ms=n*20,source=str((p/'trace.npz').relative_to(root.parent)),
        trace=r['npz'])
    return [row],*[[dict(**ids,**a) for a in block] for block in (checks,photos,events)]

def run(root,dest,n):
    from . import edge
    phase=root.name in ('相位','净空')
    maps,model,meta=edge.config() if phase else sim.config()
    modes=('alert',) if root.name=='净空' else edge.MODES if phase else sim.MODES
    plan=m.load(root/'设计.json')
    require(maps==plan['maps'] and meta==plan['model'],'configuration')
    require([m.load(edge.folder(root,r)/(s+'.json')) for s,r in plan['jobs']]==m.load(root/'运行.json'),'jobs')
    sites=sorted(maps)[:4] if root.name in ('开发','复跑') else sorted(maps)[4:]
    if phase:sites=sorted(maps)
    require(plan['jobs']==[[s,r] for s in sites for r in modes],'coverage')
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(audit,[(root,model,plan,s,r) for s,r in plan['jobs']]))
    dest.mkdir()
    for i,name in enumerate(('任务','回执','点检','横穿')):
        table=[a for run in rows for a in run[i]]
        csv_out(dest/(name+'.csv'),table)
        print(name,len(table))
        if i==0:
            for mode in modes:
                x=[a for a in table if a['mode']==mode]
                print(mode,'strict',sum(a['strict'] for a in x),'unexposed',sum(a['no_occupied_permit'] for a in x),
                    'median', {k:float(np.median([r[k] for r in x if r[k] is not None])) for k in ('delay_ms','zero_ms','stable_ms','after_entry_mm')},
                    'stopped',[(a['site'],a['reason']) for a in x if not a['strict']])
if __name__=='__main__':run(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
