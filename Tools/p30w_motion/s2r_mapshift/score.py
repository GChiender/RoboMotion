"""Recompute outcomes from physics, control, grants and RGB evidence."""
from pathlib import Path
from math import dist,degrees,atan2,sin,cos
import json,sys
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from s2r_obstruction.review import dump
from s2r_obstruction.clear import audit
from s2r_obstruction.route import augment
from s2r_obstruction.optic import render,read_rgb
from .source import HERE,CASES,put,sha,load,require
from .proof import authorize,brake
from .world import FAULTS
def goal(mode,c):
    if mode=='stale':return 'stale'
    if mode=='blind':return 'no_anchor'
    if mode=='late':
        r=c['detour']['result']
        if not r:return 'isolated'
        if not r['order']:return 'returned'
    return 'complete'

def envelope(s,fault,d,path):
    changes=d['changes']
    if not changes:return audit(s,[],path,None)
    start=(changes[0][0]+3200)//20
    end=(changes[1][0]+3200)//20 if len(changes)==2 else len(path)
    checks=[audit(s,[],path,None),audit(s,fault,path[:end],start)]
    if end<len(path):
        # On removal, cover the complete last interval with the previous obstacles.
        checks[1]=audit(s,fault,path[:end+1],start)
    return min(checks,key=lambda a:a['lower_m'])

def evidence(d,folder,path,s,extra):
    frames=[]
    if not d['boards']:
        require(not (folder/'sign.npz').is_file(),'unproven observations')
        return frames
    with np.load(folder/'sign.npz',allow_pickle=False) as z:rgb=z['rgb']
    require(len(rgb)==3*len(d['boards']),'count')
    for i,r in enumerate(d['boards']):
        require(r['ms']==r['start']+600,'age')
        words=[]
        for k,rec in enumerate(r['captures']):
            stamp=rec['ms']
            version=sum(t<=stamp for t,_ in d['changes'])
            require(rec['version']==version and stamp==r['start']+k*100,'exposure')
            scene=augment(s,extra) if version==1 else s
            im=render(scene,d['plans'][0]['legs'][0],path[(stamp+3200)//20],'closed' if version==1 else 'open')
            word=read_rgb(im)['reading']
            require(np.array_equal(im,rgb[i*3+k]) and rec['reading']==word,'pixels')
            words.append(word)
        if r['decision']!='hold':
            require(r['current']==r['version'] and r['stamp']==r['ms'] and
                words==(['closed'] if r['blocked'] else ['open'])*3,'stale pickup')
        frames.append(dict(round=i+1,ms=r['ms'],version=r['version'],current=r['current'],
             map_age=r['ms']-r['stamp'],old=r['legacy'],decision=r['decision'],reason=r['reason'],
             locked=int(r['blocked']),word='/'.join(words)))
    return frames

def one(task):
    base,site,mode,entry=task
    meta,s,cfg=entry
    tag=dict(site=site,mode=mode)
    folder=base/(site+'_'+mode)
    d=json.loads((folder/'log.json').read_text())
    require(d['site']==site and d['mode']==mode and d['offline'] and not d['hardware'],'identity')
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        raw,mit,c,obs=(z[k] for k in ('state','mit','control','sensors'))
    n=(d['ms']+3200)//20
    require(raw.shape==(n+1,46) and mit.shape==(n,16,6) and c.shape==(n,8)
        and obs.shape==(n,12) and c[0,0]==-3200 and all(np.isfinite(x).all() for x in (raw,mit,c,obs)),'clock')
    require(np.allclose(np.linalg.norm(raw[:,3:7],axis=1),1.,atol=1e-8) and
        np.max(np.linalg.norm(np.diff(raw[:,:2],axis=0),axis=1))<.02,'jump')
    events=d['events']
    permit=authorize(events,c,obs)
    stop=brake(d,raw,c,obs)
    path=raw[:,[0,1,-1]]
    extra=cfg['blocked' if mode=='reopen' else 'detour']['extra']
    swept=envelope(s,extra,d,path)
    frames=evidence(d,folder,path,s,extra)
    require(d['plans'][0]==cfg['normal']['result'],'order')
    grants=[e for e in events if e['status']=='ACCEPTED']
    if d['boards'] and d['boards'][0]['decision']=='hold':
        mark=d['boards'][0]['ms']
        cutoff=d['boards'][-1]['ms']
        require(not any(mark<=x['ms']<=cutoff for x in grants) and
                not np.any(c[(mark+3200)//20:(cutoff+3200)//20,5:]),'old route revived')
        if len(d['plans'])==2:
            after=[e for e in grants if e['ms']>mark]
            require(not after or (after[0]['ms']>=cutoff+2400 and after[0]['job']!=grants[0]['job']),'revocation')
    acts=[]
    for j,item in enumerate(d['receipts']):
        require(item['action']==grants[j]['active'] and grants[j]['ms']==item['begin'],'action')
        row=(item['end_ms']+3200)//20
        loc=path[row]
        e=dist(loc[:2],item['end'])
        h=loc[2]-item['yaw']
        angle=abs(degrees(atan2(sin(h),cos(h))))
        velocity=np.max(np.linalg.norm(raw[row-24:row+1,7:9],axis=1))
        spin=np.max(np.abs(raw[row-24:row+1,12]))
        ok=e<=.08 and angle<=5 and velocity<=.01 and spin<=.05
        acts.append(dict(**tag,idx=j,action=item['action'],station=item['station'],skill=item['step']['skill'],
            begin_ms=item['begin'],end_ms=item['end_ms'],success=int(item['success']),true_ok=int(ok),
            distance_mm=1000*e,yaw_deg=angle,speed=velocity,spin=spin,
            obs_mm=1000*item['error'][0],obs_deg=item['error'][1]))
    require([x['action'] for x in acts if x['success']]==[x['active'] for x in events if x['report']],'receipts')
    order=d['stations']
    require(len(order)==len(set(order)) and order==[x['station'] for x in acts if x['skill']=='inspect' and x['success']],'revisit')
    require(all(v['result']==('alarm' if (int(site[1:])+v['station'])%4==0 else 'normal') for v in d['visits']),'station')
    home=dist(path[-1,:2],s['start'])
    target=goal(mode,cfg)
    correct=target==d['outcome']
    if d['outcome'] in ('complete','returned'):
        require(events[-1]['status']=='COMPLETED','home')
        correct=correct and home<=.08 and (sorted(order)==[1,2,3] if target=='complete' else len(order)==1)
    if d['outcome'] in ('isolated','stale','no_anchor'):
        correct=correct and len(order)==1 and events[-1]['status']=='CANCELLED'
    if mode in FAULTS:
        correct=correct and d['trigger'] is not None and (
           (mode=='jitter' and not stop) or (mode=='drift' and stop is not None and stop['resume_ms']>0)
           or (mode=='blind' and stop is not None and stop['resume_ms']==-1))
    if mode in ('blink','reopen','late','stale'):
        correct=correct and bool(frames and frames[0]['decision']=='hold')
    stable=bool(d['settled'] and np.max(np.linalg.norm(raw[-25:,7:9],axis=1))<=.01 and np.max(np.abs(raw[-25:,12]))<=.05)
    unsuitable=sum(r['success'] and not r['true_ok'] for r in acts)
    score=bool(correct and stable and swept['safe'] and not unsuitable)
    stat=dict(**tag,family=meta['family'],label=meta['label'],expected=target,outcome=d['outcome'],matches=int(correct),verified=int(score),
         readings=len(frames),visits=len(order),order='-'.join(map(str,order)),grants=len(grants),invalid=unsuitable,
         elapsed_ms=d['ms'],home_mm=home*1000,length=np.linalg.norm(np.diff(path[160:,:2],axis=0),axis=1).sum(),
         lower_m=swept['lower_m'],surface=swept['obstacle'],contact=int(swept['contact']),settled=int(stable),
         trigger=d['trigger'],request=None if not stop else stop['request'],resume=None if not stop else stop['resume_ms'],
         ticks=n,authorized=permit,trace=sha(folder/'trace.npz'),events=sha(folder/'log.json'))
    ids=set(range(160,len(path),25))|{n}|{(x[0]+3200)//20 for x in d['changes']}|{(x['end_ms']+3200)//20 for x in acts}
    if d['trigger']:ids.update(range((d['trigger']+3200)//20,min(n,(d['trigger']+9200)//20),2))
    for b in d['boards']:ids.update([(b['start']+3200)//20,(b['ms']+3200)//20])
    xy=[dict(**tag,ms=i*20-3200,x=round(path[i,0],5),y=round(path[i,1],5),yaw=round(path[i,2],5),
           version=int(obs[i-1,7]),fault=int(obs[i-1,6]),v=round(np.linalg.norm(raw[i,7:9]),5),
           command=round(np.linalg.norm(c[i-1,2:4]),5)) for i in sorted(ids)]
    axes=[dict(**tag,axis=j+1,low=raw[160:,13+j].min(),high=raw[160:,13+j].max(),speed=np.max(abs(raw[160:,29+j])),
               kp=mit[160:,j,3].max(),kd=mit[160:,j,4].max(),dqref=np.max(abs(mit[160:,j,1]))) for j in range(16)]
    return stat,acts,[dict(**tag,**x) for x in frames],xy,axes,[dict(**tag,**stop)] if stop else []

def summary(folder,out,n):
    from .freeze import check
    check()
    maps=load()
    tasks=[(folder,site,mode,entry) for site,entry in maps.items() for mode in CASES]
    require(len(tasks)==240 and len(list(folder.glob('*/log.json')))==240,'not all logs present')
    with ProcessPoolExecutor(n) as pool:allrows=list(pool.map(one,tasks))
    out.mkdir()
    runs=[v[0] for v in allrows]
    dump(out/'工单.csv',runs)
    for i,name in enumerate(('回执','识别','轨迹','逐轴','制动'),1):
        dump(out/(name+'.csv'),[x for rows in allrows for x in rows[i]])
    info=[]
    for mode in CASES:
        group=[x for x in runs if x['mode']==mode]
        counts=Counter(x['outcome'] for x in group)
        base=dict(mode=mode,total=len(group),passed=sum(x['verified'] for x in group),
           min_m=min(x['lower_m'] for x in group),visits=sum(x['visits'] for x in group),
           contact=sum(x['contact'] for x in group),unsettled=sum(1-x['settled'] for x in group),wrong=sum(x['invalid'] for x in group))
        info.append(dict(**base,**{k:counts[k] for k in ('complete','returned','isolated','no_anchor','stale','review','off_target','timeout')}))
    dump(out/'分组.csv',info)
    stats=[]
    for mode in ('drift','blind'):
        rows=[w for row in allrows for w in row[5] if w['mode']==mode]
        for field in ('notice_ms','hold_ms','zero_ms','measured_ms','sustained_ms','stop_mm','max_mm','from_trigger_ms','from_trigger_mm','release_ms'):
            pairs=[(v[field],v['site']) for v in rows if v[field]!=None]
            if not pairs:continue
            z=[a for a,_ in pairs]
            stats.append(dict(mode=mode,metric=field,n=len(z),minimum=min(z),p50=np.median(z),
                p95=np.percentile(z,95),maximum=max(z),worst=max(pairs)[1]))
    dump(out/'停车统计.csv',stats)
    put(out/'地图.json',{k:dict(info=m,scene=g,plans=p) for k,(m,g,p) in maps.items()})
    report=dict(cases=len(runs),classes=len({x['family'] for x in runs}),checks=sum(len(x[1]) for x in allrows),
        scans=sum(len(x[2])*3 for x in allrows),axes=sum(len(x[4]) for x in allrows),brakes=sum(len(x[5]) for x in allrows),
        **{k:sum(x[k] for x in runs) for k in ('verified','settled','ticks','matches','authorized','visits','contact','invalid')})
    put(out/'统计.json',report)
    print(report)
if __name__=='__main__':summary(HERE/'实跑',Path(sys.argv[1]),int(sys.argv[2]))
