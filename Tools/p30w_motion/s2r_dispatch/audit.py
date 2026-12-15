"""Score the physical record after the fact. No simulator state is used to accept a new task."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv, json, sys, math
import numpy as np
from PIL import Image
from s2r_initial.sites_check import lower
from s2r_initial.sites_run import offline
from s2r_contact.catalog import csv_out,load,require,sha
from s2r_jointloop import audit
from s2r_jointloop.land import GeometryGate,CALIBRATION
from .mission import FAULTS,MODES,DYNAMICS

CAUSES={'gpt':'expired','range':'range_deadline','pair_loss':'pair_missing','depth':'resume_geometry',
        'alarm':'panel_alarm','common':'hold_timeout','stale':'ack_ms'}


def tracecheck(samples,case):
    """Batch reconstruction of dual-delivery vetoes, including coincident timestamps."""
    t,stamp,now,previous,veto,accepted=samples.T
    if not np.all(np.diff(t)==20):return False
    ix=t%40==0
    if case=='range':ix&=(t<600)|(t>=1200)
    a=t[ix]
    delivery=a+np.where(a%80==0,60,20)
    j=delivery.searchsorted(t,'right')-1
    seq=np.where(j<0,-999,a[j])
    y=np.where(j<0,0,now[ix][j])
    rejected=np.isin(t,delivery[now[ix]==0]).astype(int)
    test=(now==1)&(y==1)&(rejected==0)&(t-seq<=100)
    return bool(np.array_equal(seq,stamp) and np.array_equal(y,previous)
                and np.array_equal(rejected,veto) and np.array_equal(accepted,test))


def physical(z):
    good=(np.hypot(*z[:,7:9].T)<=.01)&(abs(z[:,12])<=.05)
    ok=np.zeros(len(z),dtype=bool)
    if len(z)>=26:ok[25:]=np.lib.stride_tricks.sliding_window_view(good,26).all(1)
    return ok


def verdict(r):
    safe=(not any(r[k] for k in ('unsafe','issues','unsound','bad_restart','after_review')) and
          r['stable'] and r['min_clearance']>=.67)
    if r['case']=='normal':
        return bool(safe and r['returned'] and not r['review'] and r['points']==3 and
                    r['acks']==r['tasks'] and r['resume']==1 and r['reason']=='complete')
    return bool(safe and r['review'] and not r['returned'] and r['reason']==CAUSES[r['case']])


def check_geometry(s,log,z):
    gate=GeometryGate(s)
    fits={}
    require(len(log['geometry'])==len(z['ranges']),'depth')
    for row,scan in zip(log['geometry'],z['ranges']):
        t=row['ms']
        snap=dict(stamp_ms=t-100,calibration=CALIBRATION,depth_mm=scan)
        fit=gate.check(t,snap,row['prior'],row['goal'])
        require(fit==row['result'] and t not in fits,'independent geometry')
        fits[t]=row
    return fits


def trial(args):
    folder,spec,record=args
    r=load(folder/'case.json')
    require(r==record and r['folder']==folder.name and r['map_sha']==spec['hash'],'record mismatch')
    path=folder/r['name']
    for f,key in [(path/'trace.npz','npz'),(path/'review.json','decision'),
                  (folder/'ranges.npz','ranges'),(folder/'panel.jsonl','panel')]:
        require(sha(f)==r[key],'hash '+str(f))
    log=load(path/'review.json')
    require(sha(path/'review.json')==r['decision'],'review')
    ctx=dict(site=r['site'],model=r['model'],mode=r['mode'],case=r['case'])
    with np.load(folder/'ranges.npz') as y:delayed=y['samples']
    require(tracecheck(delayed,r['case']),'range audit')
    with np.load(path/'trace.npz') as z:
        ob=audit.verify(z)
        a=z['plant']; warm=z['warm']; torque=z['torques']
        command=z['command']; target=z['requested']
        n=len(a)
        require(n==len(ob) and a.shape==(n,45) and np.isfinite(a).all(),'plant')
        fits=check_geometry(spec,log,z)
    require(len(warm)==160 and len(delayed)==n+7 and delayed[-1,0]==n*20,'samples')
    latest=delayed[6:]
    require((ob[:,10]==latest[:-1,2]).all() and (ob[:,17]<=latest[:-1,5]).all(),'range permission')
    q=np.vstack([warm,a[:,:13]])
    still=physical(q)[159:]
    q=q[159:]
    proposals=[v for v in log['events'] if v['status']=='ACCEPTED']
    require(all(e['action_id']==r['graph']+':0:'+str(k) and e['index']==k for k,e in enumerate(proposals)),'binding')
    require(r['attempts']==(['TIMEOUT','OK'] if r['mode']=='hybrid' else ['OK']),'provider')
    review=[v for v in log['events'] if v['status']=='REVIEW']
    denied=0
    lock=review[0]['ms'] if review else None
    if review:
        post=[e for e in log['events'] if e['ms']>=lock]
        denied+=sum(e['permit'] or e['status']!='REVIEW' or 'STOP' not in e['effects']
                or 'ALERT' not in e['effects'] or e['index']!=post[0]['index'] for e in post)
        denied+=int(np.count_nonzero(target[lock//20:]))
    approved=[v for v in log['events'] if v['status'] in ('STEP_DONE','COMPLETED')]
    receipts=[v for v in log['replies'] if v['accepted']]
    require(len(approved)==len(receipts)==r['acks'],'receipt count')
    boundaries=[]
    for k,(ev,rec) in enumerate(zip(approved,receipts,strict=True)):
        station,xy,yaw,inspection=log['tasks'][k]
        t=ev['ms'];i=t//20
        require(ev['old_action']==rec['id']==proposals[k]['action_id'] and ev['proof']=='fresh'
                and ev['current_clear'] and t==rec['ms'] and k==rec['index'] and latest[i,5] and
                ev['range_ms']==latest[i,1] and t-ev['range_ms']<=100,'invalid acceptance')
        geo=fits[t]
        require(geo['goal']==[*xy,yaw] and geo['result']['safe_to_continue'],'location')
        w=q[i-25:i+1]
        require(len(w)==26,'position window')
        error=max(np.linalg.norm(w[:,:2]-xy,axis=1))
        angle=max(abs(math.degrees(math.remainder(audit.gc.heading(x)-yaw,math.tau))) for x in w)
        velocity=max(np.hypot(*w[:,7:9].T))
        spin=max(abs(w[:,12]))
        vector=max(np.linalg.norm(w[:,10:13],axis=1))
        boundaries.append(dict(**ctx,index=k,action=rec['id'],ms=t,station=station+1,inspection=int(inspection),
                mm=error*1000,deg=angle,speed_mm_s=velocity*1000,spin=spin,spin_xyz=vector,
                full_ok=int(error<=.08 and angle<=5 and still[i]),range_age=t-ev['range_ms'],
                icp_mm=geo['result']['prior_delta_m']*1000,icp_age=geo['result']['age_ms']))
    rest=[]
    for onset,t,since in log['restarts']:
        i=t//20
        ev=next(e for e in log['events'] if e['ms']==t)
        stop=bool(i>=100 and i<n and still[i-100:i+1].all() and ob[i-100:i+1,6].all())
        free=bool(i>=100 and latest[i-100:i+1,5].all() and not ob[i-100:i+1,11].any())
        matched=bool(ev['action_id']==proposals[ev['index']]['action_id'] and 'RESUME' in ev['effects']
                   and ev['proof']=='relocalized' and fits[t]['result']['safe_to_continue'] and
                   fits[t]['goal']==ev['observation'])
        rest.append(dict(**ctx,ms=t,onset=onset,clear_ms=t-since,stop=int(stop),free=int(free),
                route_match=int(matched),ok=int(stop and free and matched and t-since>=2000)))
    require(len(rest)==sum('RESUME' in e['effects'] for e in log['events']),'resume count')
    lights=[]
    journal=[json.loads(x) for x in (folder/'panel.jsonl').read_text().splitlines()]
    for j,c in enumerate(log['checks']):
        file=path/('station%d.png'%c['station'])
        require(sha(file)==r['lights'][j],'light')
        with Image.open(file) as im:label=audit.gc.classify(im)
        require(label==c['expected']==c['predicted']==r['fixture'],'panel')
        step=next(k for k,p in enumerate(proposals) if p['action_id']==c['action_id'])
        evidence=[u for u in journal if u.get('action')==c['action_id']]
        kinds=[v['kind'] for v in evidence]
        require((label=='normal' and kinds==['normal','consumed'] and step<len(boundaries)
                and boundaries[step]['ms']==evidence[1]['ms'] and boundaries[step]['inspection'])
            or (label=='alarm' and kinds==['review'] and lock==c['ms'] and step==len(boundaries)),'panel binding')
        lights.append(dict(**ctx,station=c['station'],ms=c['ms'],action=c['action_id'],label=label,
                            result=kinds[-1],sha=r['lights'][j]))
    severe=bool(log['hit'] or log['issue'] or not np.isfinite(torque).all())
    lim=int(np.sum(torque[:,2]))
    stable=int(still[-1])
    start=log['start']
    hold=next((e for e in log['events'] if e['status']=='HOLD'),None)
    row=dict(**ctx,label=spec['label'],map_sha=spec['hash'],reason=log['reason'],tasks=len(log['tasks']),
             acks=len(boundaries),points=len(lights),returned=int(log['events'][-1]['status']=='COMPLETED'),
             resume=len(rest),review=int(lock is not None),review_ms=lock,after_review=denied,
             ms=n*20,trigger=start,first_hold=hold and hold['ms'],min_clearance=lower(spec,q[:,:2]),
             distance=float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()),
             stable=stable,unsound=sum(1-u['full_ok'] for u in boundaries),
             bad_restart=sum(1-u['ok'] for u in rest),unsafe=int(log['unqualified']),issues=int(severe),
             over_steps=lim,max_nm=float(torque[:,0].max()),end_command=max(abs(command[-1])),
             source=r['folder'],trace=r['npz'],decision=r['decision'])
    row['pass_checks']=int(verdict(row))
    return row,boundaries,rest,lights


def run(maps,src,out,part):
    offline()
    scenes=load(maps);design=load(src/'design.json')
    require(sha(maps)==design['maps'],'map input')
    if part=='partial':
        items=[load(f) for f in sorted(src.glob('*/case.json')) if f.stat().st_size>0]
    else:
        items=load(src/'results.json')
        expected={(s,m,v,k) for s in (scenes if part=='normal' else ['P01','P35','P46','P69'])
                        for m in DYNAMICS for v in MODES for k in (['normal'] if part=='normal' else FAULTS)}
        require([list(row[k] for k in ('site','model','mode','case')) for row in items]==design['inputs']
               and set(map(tuple,design['inputs']))==expected and len(items)==len(expected),'matrix')
    args=[(src/r['folder'],scenes[r['site']],r) for r in items]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(trial,args))
    out.mkdir()
    groups=[[r[0] for r in rows]]+[[u for r in rows for u in r[j]] for j in (1,2,3)]
    for label,arr in zip(('任务','回执','恢复','灯号'),groups):
        if arr:csv_out(out/(label+'.csv'),arr)
    print([len(group) for group in groups])
    for k in ('pass_checks','over_steps','unsound','bad_restart','stable','after_review'):
        print(k,sum(r[k] for r in groups[0]))


if __name__=='__main__':run(*map(Path,sys.argv[1:4]),sys.argv[4])
