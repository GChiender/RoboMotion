"""Reconstruct handoffs and station decisions independently of the single-job summary."""
from pathlib import Path
import csv,json,sys,math
from hashlib import sha256
import numpy as np
from PIL import Image
from .run import HERE,PARENT,require,sha
from s2r_earlystop import fixtures
from s2r_watch.stage import Gate
from s2r_clearview.veto import Observe

def load(path):return json.loads(path.read_text())
def one(root,name):
    (file,)=root.rglob(name)
    return file
def output(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def continuity(cut,plant,b):
    n=cut//20
    ticks=np.arange(cut,min(cut+4000,len(plant)*20)+1,20)
    require(cut==20*n and n>0 and b.shape==(len(ticks),47) and np.array_equal(ticks,b[:,0])
        and abs(b[:,1]-(ticks/1000+3.2)).max()<1e-6 and np.array_equal(b[:,2:],plant[n-1:n-1+len(b)]),'broken physics boundary')
    return len(b)

def finish(a):
    ix=np.flatnonzero(a)
    return 20*(int(ix[-1])+1) if len(ix) else 0

def revoked(f,v,q,a,active,p):
    i=f//20
    require(0<i<len(a) and v[i,0]==f and v[i:,18].all() and not v[:i,18].any()
            and not v[i:,17].any() and not q[i:].any() and not a[-5:].any() and not active[-5:].any(),'post alarm')
    return finish(a[i:].any(axis=1)),finish(active[i:]),float(np.linalg.norm(p[i:,:2]-p[i-1,:2],axis=1).max()*1000)

def witness(site,t,action,slot,d,s,ms,pixels):
    require(d['allow'] is True and d['reason']==s['reason']=='matched' and
         d['captured']==s['capture']==t and d['decision']==s['decision']==ms and ms==t+1400
         and d['pixels']==pixels and d['action']==s['action']==action and d['slot']==s['station']==slot
         and d['vote']=='normal' and action.endswith(':0:'+str(d['step'])),'proof identity')
    for source,packet,offsets in [('shaft',s,[900,1100,1300]),('contact',d,[1100,1300])]:
        for n,(e,offset) in enumerate(zip(packet['samples'],offsets,strict=True)):
            require(e['at']==t+offset and e['rx']==e['at']+20 and e['rx']<=ms
                    and e['source']==f'{site}/{slot}/{source}','sample timing')
            if source=='shaft':require(e['seq']==n and e['pulses']==offset,'shaft rate')
            else:require(e['same'] and e['sequence']==n+1 and e['running'] and not e['tripped'],'contact')

def visits(folder,meta,report,bundle):
    site=meta['site']
    pictures=bundle['pictures']
    a=load(one(folder,site+'-contact.json'))['decisions']+bundle['receipts']
    b=load(one(folder,site+'-shaft.json'))+bundle['shafts']
    signatures=set()
    replies={v['id']:v for v in report['replies'] if v['accepted']}
    out=[]
    for i,(p,c) in enumerate(zip(pictures,report['checks'],strict=True)):
        job,slot=divmod(i,3);job+=1;slot+=1
        rel=('second/' if job==2 else '')+f'station{slot}.png'
        path=one(folder,'rounds.json').parent/rel
        require((job,slot,rel)==(p['job'],p['number'],p['path']) and sha(path)==p['image']
                and p['action']==c['action_id'] and c['ms']==p['t'] and c['station']==slot,'identity')
        seed=9620000+(job-1)*100000+int(site[1:])*100+slot
        with Image.open(path) as im:
            h=sha256(im.tobytes()).hexdigest()
            replay=h in signatures
            if replay:seed-=100000
            orig=next(fixtures.frames([dict(n=slot,expected='normal',variant='clean',seed=seed)]))
            require(im.mode==orig.mode and np.array_equal(im,orig) and h==p['pixels']
                and fixtures.Reader(True).vote(im)=='normal','station image')
        require(replay==(meta['arm']=='copy' and i==4) and p['vote']==('unknown' if replay else 'normal'),'duplicate')
        signatures.add(h)
        ack=replies.get(p['action'])
        decision=None
        if ack:
            decision=ack['ms']
            require(not replay,'replay accepted')
            witness(site,p['t'],p['action'],slot,a[i],b[i],decision,h)
        out.append(dict(**meta,job=job,station=slot,capture=p['t'],seed=seed,duplicate=int(replay),
             accepted=int(bool(ack)),decision=decision,action=p['action'],pixels=h,path=rel,sha256=p['image']))
    require(sum(x['accepted'] for x in out)==len(b)==sum(v['allow'] for v in a),'missing evidence')
    return out

def handoff(m,folder,review,r,states,cmd,req,obs,mit,active,broken):
    cut=r['cut']
    if not cut:
        require(not r['window'] and not r['release'] and not list(folder.rglob('home.json')),'dispatch despite refusal')
        return 0,None,None
    home=load(one(folder,'home.json'))
    bound=np.load(one(folder,'boundary.npz'))['records']
    count=continuity(cut,states,bound)
    i=cut//20
    z=next(x for x in review['events'] if x['ms']==cut)
    require(z['complete'] and z['action']['skill']=='return_home' and z['old_action'].startswith(home['session']+':')
       and r['session']!=home['session'] and home['home']==cut and home['serial']==z['serial']==obs[i,15]
       and r['mode']!=home['mode'] and home['route']==load(one(folder,'case.json'))['route_sha'],'bad handoff')
    e=next(x for x in review['events'] if x['ms']>cut)
    if not broken:
        require(e['ms']==cut+200 and e['initial_watch']=='initial' and e['status']=='QUEUED','watch did not begin')
    gate=Gate(review['tasks'][-1][1]);gate.last=cut;gate.image=z['serial'];gate.new_image=cut
    for w in r['window']:
        t=w['t'];v=obs[t//20]
        require(t==v[0] and np.allclose([*w['xy'],w['serial'],w['age_ms']],v[[2,3,15,16]],atol=1e-9,rtol=0)
              and w['still']==bool(v[6]) and w['blocked']==bool(v[7]) and w['free']==bool(v[10] and not v[11]),'handoff sample')
        ready=gate.sample(t,**{k:x for k,x in w.items() if k not in ('t','ready','phase')})
        require(ready==w['ready'] and gate.phase==w['phase'],'bay')
    require(gate.release==r['release'],'waiting gate')
    end=(r['release'] or r['counter'])//20
    require(not active[i-5:i].any() and not cmd[i-5:end].any() and not req[i-5:end].any()
        and not mit[i-5:end,12:,1].any() and not obs[i:end,17].any(),'premature release')
    first=np.flatnonzero(req[i:].any(axis=1))
    move=int(first[0]*20+cut) if len(first) else None
    if move:require(move>=gate.release>=cut+3000,'observation')
    return count,move,home

def graph(meta,review,r,home,pictures,states):
    cut=r['cut']
    timeline=review['events']
    times=[e['ms'] for e in timeline]
    require(times[0]==0 and times[-1]==r['counter'] and all(0<j-i<=200 for i,j in zip(times,times[1:])),'event gap')
    info=[]
    for job,slot in enumerate(([home,r] if home else [r]),1):
        scope=lambda t:job==1+int(bool(cut and t>cut))
        events=[e for e in timeline if scope(e['ms'])]
        replies=[e for e in review['replies'] if scope(e['ms'])]
        good=[e for e in replies if e['accepted']]
        n=len(review['tasks'])
        end=events[-1];session=slot['session']
        require(slot['attempts']==(['OK'] if slot['mode']=='gpt' else ['TIMEOUT','OK'])
          and all(not e['action_id'] or e['action_id'].startswith(session+':0:') for e in events),'proposal or ID')
        success=[x for x in events if x['status'] in ('STEP_DONE','COMPLETED')]
        for j,(e,g) in enumerate(zip(success,good,strict=True)):
            require(e['ms']==g['ms'] and e['stop'] and e['done'] and e['proof']=='fresh'
                and e['old_action']==g['id']==session+':0:'+str(j) and g['index']==j and
                0<=g['measured_m']<=.08 and 0<=g['measured_deg']<=5,'step receipt')
        accepted=sum(x['accepted'] for x in pictures if x['job']==job)
        require(accepted==sum(review['tasks'][x['index']][3] for x in good),'bad visit')
        complete=end['complete']
        require(complete==(len(good)==n and accepted==3) and complete==(end['status']=='COMPLETED')
              and (complete or end['status']=='REVIEW'),'terminal status')
        p=states[end['ms']//20-1]
        yaw=math.degrees(math.atan2(2*(p[3]*p[6]+p[4]*p[5]),1-2*(p[5]**2+p[6]**2)))
        mm=1000*math.dist(p[:2],review['tasks'][-1][1])
        if complete:require(mm<=80 and abs(yaw)<=5 and end['action']['skill']=='return_home','true pose')
        info.append(dict(**meta,job=job,mode=slot['mode'],session=session,start_ms=events[0]['ms'],end_ms=end['ms'],
                   complete=int(complete),ms=end['ms']-(cut if job==2 else 0),acks=len(good),steps=n,stations=accepted,
                   reason='complete' if complete else r['reason'],endpoint_mm=mm,endpoint_deg=yaw))
    return info

def model(folder,previous,broken=False,store=None):
    arm=folder.parent.name;site=folder.name
    meta=dict(site=site,arm=arm)
    def jsonfile(n):return load(one(folder,n+'.json'))
    r=jsonfile('rounds');review=jsonfile('review');case=jsonfile('case')
    design=jsonfile('设计');registration=design['unified']
    here=Path(__file__).parent
    from .run import CLOCK,PIN
    auth=registration['sameworld']
    require(not design['device'] and not r['hardware'] and r['offline'] and auth['parent']==PIN and auth['clock']==CLOCK
        and auth['plan']==sha(HERE/'plan.md') and arm==r['arm']==auth['arm'] and
        all(sha(here/(k+'.py'))==h for k,h in (auth['code']|registration['revisit']).items()) and
        (('anchor' not in registration) if broken else registration['anchor']==sha(here/'anchor.py')),'unbound execution')
    layout=jsonfile('地图')[site]
    trace=one(folder,'trace.npz')
    require(sha(trace)==case['npz'] and sha(one(folder,'review.json'))==case['decision']
        and review['layout']==site==case['site'] and not any(review[k] for k in ('unqualified','issue','hit'))
        and r['counter']==case['ms'] and review['model']=='sr9' and r['fault']==review['fault']
        and r['reason']==review['reason']==case['end'],'meta')
    with np.load(trace) as z:
        p,cmd,req,v,mit,names,warm=[z[k] for k in ('plant','command','requested','observations','mit','axis','warm')]
    with np.load(one(folder,'hold.npz')) as z:
        active=(z['peak_xy'][160:]>.01)|(z['peak_spin'][160:]>.05)
    n=len(p)
    require(n==len(active) and warm.shape==(160,13) and p.shape==(n,45) and cmd.shape==req.shape==(n,3)
        and mit.shape==(n,16,6) and len(set(names))==16 and all(x.endswith('_foot_joint')==(j>=12) for j,x in enumerate(names))
        and all(np.isfinite(a).all() for a in (p,cmd,req,mit,warm)) and n*20==r['counter']
        and np.array_equal(v[:,0],np.arange(n)*20) and not req[v[:,17]==0].any()
        and not active[-5:].any() and not cmd[-5:].any() and not mit[-5:,12:,1].any(),'command or feedback')
    pictures=visits(folder,meta,review,r)
    b,move,home=handoff(meta,folder,review,r,p,cmd,req,v,mit,active,broken)
    jobs=graph(meta,review,r,home,pictures,p)
    complete=sum(x['complete'] for x in jobs)
    fault=zero=quiet=travel=None
    if r['fault']:
        fault=int(v[v[:,18]>0,0][0])
        zero,quiet,travel=revoked(fault,v,req,cmd,active,p)
        require(complete<2 and r['fault']==r['reason'],'incomplete')
    elif r['reason']=='action_timeout':
        fault=next(e['ms'] for e in review['events'] if e['status']=='REVIEW')
        i=fault//20
        require(complete<2 and not v[:,18].any() and not v[i:,17].any() and not req[i:].any(),'timeout')
        zero,quiet=finish(cmd[i:].any(axis=1)),finish(active[i:])
        travel=float(np.linalg.norm(p[i:,:2]-p[i-1,:2],axis=1).max()*1000)
    else:require(complete==2 and not v[:,18].any() and r['reason']=='complete','no terminal state')
    n1=(r['cut'] or r['counter'])//20
    parent=0
    if site=='V702' and arm=='normal':
        with np.load(one(PARENT/'长队/V702','trace.npz')) as prior:
            for key,z in [('warm',warm),('observations',v),('plant',p),('command',cmd),('requested',req),('mit',mit)]:
                require(np.array_equal(prior[key],z[:len(prior[key])]) and (key=='warm' or len(prior[key])==n1),'V702 prefix '+key)
            parent=n1
    changed=0
    reason=None
    if previous:
        other=previous/arm/site
        earlier=load(one(other,'rounds.json'))
        reason=earlier['reason']
        require(earlier['cut']==r['cut'],'changed cutoff')
        with np.load(one(other,'trace.npz')) as old:
            for key,z in [('plant',p),('command',cmd),('observations',v),('requested',req),('mit',mit)]:
                a=old[key]
                require(np.array_equal(a[:n1],z[:n1]),'changed first job')
                if key=='requested':
                    k=min(n,len(a))
                    delta=np.flatnonzero((a[:k]!=z[:k]).any(axis=1))
                    if len(delta):changed=int(delta[0])*20
    steps=[]
    for job in jobs:
        i=0 if job['job']==1 else n1
        j=job['end_ms']//20
        for x,name in enumerate(names):
            q=p[i:j,13+x];dq=p[i:j,29+x]
            steps.append(dict(**meta,job=job['job'],axis=name,samples=j-i,min_q=q.min(),max_q=q.max(),
                peak_speed=abs(dq).max(),end_speed=dq[-1],peak_target_speed=abs(mit[i:j,x,1]).max(),
                peak_target_position=abs(mit[i:j,x,0]).max(),peak_kp=mit[i:j,x,3].max(),peak_kd=mit[i:j,x,4].max()))
    if store is not None:
        store.extend((jobs,pictures,steps))
    return dict(**meta,label=layout['label'],family=layout['family'],control=int(site in ('V701','V707','V719','V721')),
        mode=jobs[0]['mode'],next_mode=r['mode'] if home else None,complete=complete,first_ms=r['cut'],release_ms=r['release'],
        move_ms=move,end_ms=r['counter'],steps1=jobs[0]['acks'],steps2=jobs[1]['acks'] if home else 0,
        stations=sum(x['stations'] for x in jobs),captures=len(pictures),reason=r['reason'],fault_ms=fault,zero_ms=zero,
        quiet_ms=quiet,travel_mm=travel,metres=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()),
        old_reason=reason,changed_ms=changed or None,boundary=b,prior_ticks=parent,ticks=n,axes=len(names),
        trace=case['npz'],route=case['route_sha'],source=str(trace.relative_to(folder.parent.parent)))

def suite():
    return [('normal',f'V{n}') for n in range(701,733)]+[(k,'V702') for k in ('before','after','copy','contact')]

def run_job(args):
    src,prior,broken,arm,site=args
    evidence=[]
    v=model(src/arm/site,prior,broken,evidence)
    return [v],*evidence

def score(src,target,workers,broken=False):
    from concurrent.futures import ProcessPoolExecutor
    prior=None if broken else HERE/'物理'
    with ProcessPoolExecutor(workers) as pool:
        reports=list(pool.map(run_job,[(src,prior,broken,x,y) for x,y in suite()]))
    tables=[[r for grp in rows for r in grp] for rows in zip(*reports)]
    cases,jobs,photos,axes=tables
    require(len(cases)==36 and len(axes)==len(jobs)*16,'matrix incomplete')
    if not broken:
        for v,reason,got in zip(cases[-4:],['image_deadline','image_deadline','cross_mission_duplicate','contact_trip'],[3,3,4,4]):
            require(v['reason']==reason and v['stations']==got and not v['steps2'] if got==3 else
                   v['reason']==reason and v['stations']==got and v['captures']==5,'stress')
        require(cases[-4]['first_ms'] is None and cases[-3]['first_ms'] and cases[-3]['move_ms'] is None,'unsafe handoff')
    target.mkdir()
    for name,t in zip(['场景','工单','站点','逐轴'],tables):
        output(target/(name+'.csv'),t)
    print('scored',target,[len(t) for t in tables],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='single':
        p=Path(sys.argv[2])
        print(json.dumps(model(p,HERE/'物理'),ensure_ascii=False))
    else:score(Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),sys.argv[1]=='before')
