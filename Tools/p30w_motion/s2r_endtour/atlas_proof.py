"""Audit emitted events and geometry without invoking the dispatcher or advancing a plant."""
from math import dist
from itertools import pairwise
from .atlas import check,goals,augment,clearance,near,BODY,RADIUS,EPS,segment_margin,clear

def separates(s,wall,station):
    l,b,r,t,h=wall
    w,d=s['size']
    xy=goals(s)[station]
    def apart(lo,hi,a,b):
        return min(a,b)<=lo-RADIUS+EPS and max(a,b)>=hi+RADIUS-EPS
    return (0<=l<r<=w and 0<=b<t<=d and h>0 and
        ((l==0 and r==w and apart(b,t,s['start'][1],xy[1])) or
         (b==0 and t==d and apart(l,r,s['start'][0],xy[0]))))

def same(row,**values):
    for key,v in values.items():
        if isinstance(v,float):ok=abs(float(row[key])-v)<=EPS
        else:ok=str(row[key])==('' if v is None or v=='' else str(v)) or row[key]==v
        check(ok,'mismatch '+key+' '+str(row.get('site')))

def certify(row,events,lines,visits,s,configs):
    site,mode=row['site'],row['mode']
    tag=dict(site=site,mode=mode)
    stops=goals(s)
    normal=configs['normal']['result']
    fault=configs[mode]
    action=fault['result']
    first,second,_=normal['order']
    modified=augment(s,fault['extra'])
    if mode!='normal':
        check(near(modified,normal['legs'][0 if mode=='reject' else 1])<RADIUS-EPS,'not obstructed')
        check(clearance(modified,stops[first])>=RADIUS-EPS,'current pose')
        if mode in ('isolated','reject'):
            check(action is None and separates(s,fault['extra'][-1],first),'wall proof')
        if mode in ('isolated','blocked'):
            check(clearance(modified,stops[second])<RADIUS-EPS and
                 (action is None or not action['order']),'restricted station')
    pos=stops[0]
    n=j=k=grants=brakes=leg_count=0
    travelled=0.
    margin=None
    seen=[]
    for phase in range(2 if mode!='normal' and action else 1):
        mission=f'atlas-{site}-{mode}-{phase}:P30W:1'
        stage=dict(**tag,phase=phase,mission=mission)
        cursor=0
        def event(status,reason,action_id='',skill='',target='',receipt=0,blocked=0,confirmed=0):
            nonlocal n,grants,brakes
            check(n<len(events),'missing event')
            r=events[n]
            stopped=status in ('CANCELLED','HOLD')
            effects='STOP' if stopped else 'EXECUTE' if status=='ACCEPTED' else ''
            same(r,**stage,n=n,t_ms=n*250,status=status,reason=reason,effects=effects,cursor=cursor,
                 range_ok=confirmed,blocked=blocked,cancel=int(status=='CANCELLED'),action_id=action_id,
                 skill=skill,target=target,receipt=receipt,x=float(pos[0]),y=float(pos[1]))
            check(len(r['request_sha'])==64,'request digest')
            n+=1
            grants+=int(status=='ACCEPTED')
            brakes+=int(stopped)
        if phase:
            event('HOLD','occupied',blocked=1)
            event('HOLD','await_clearance')
            for i in range(8):event('HOLD','wait_clear',confirmed=1)
        if mode!='reject':
            event('QUEUED','await_next_observation',confirmed=phase)
            plan=action if phase else normal
            scene=modified if phase else s
            targets=list(plan['order'])+[0] if phase or mode=='normal' else [first]
            for leg,target in enumerate(targets):
                goal=stops[target]
                label=('','checkpoint','blue_corner','front_desk')[target]
                aid=mission+':0:'+str(cursor)
                event('ACCEPTED','simulated',aid,'navigate' if target else 'return_home',label)
                leg_count+=1
                path=plan['legs'][leg]
                check(path[0]==pos and path[-1]==goal and len(path)>1,'plan mismatch')
                for idx,(a,b) in enumerate(pairwise(path)):
                    check(j<len(lines),'missing segment')
                    d=segment_margin(scene,a,b)
                    check(d>=RADIUS-EPS and clear(scene,a,b) and dist(a,b)>0,'swept collision')
                    same(lines[j],**stage,leg=leg,station=target,action_id=aid,part=idx,
                         x=float(a[0]),y=float(a[1]),u=float(b[0]),v=float(b[1]),
                         length=dist(a,b),margin=d,body_clear=d-BODY)
                    margin=d if margin is None else min(margin,d)
                    travelled+=dist(a,b)
                    j+=1
                pos=goal
                cursor+=1
                event('STEP_DONE' if target else 'COMPLETED','measured',aid,receipt=1)
                if target:
                    check(target not in seen and k<len(visits),'missing or extra target')
                    aid=mission+':0:'+str(cursor)
                    event('ACCEPTED','simulated',aid,'inspect',label)
                    cursor+=1
                    event('STEP_DONE','measured',aid,receipt=1)
                    same(visits[k],**stage,station=target,action_id=aid,n=n-1,
                         x=float(goal[0]),y=float(goal[1]),error=0.)
                    k+=1
                    seen.append(target)
        if not phase and mode!='normal':
            event('HOLD','occupied',blocked=1)
            event('CANCELLED','cancelled',blocked=1)
    check((n,j,k)==(len(events),len(lines),len(visits)),'orphan evidence')
    home=pos==stops[0]
    missing=[x for x in (1,2,3) if x not in seen]
    if mode=='reject':
        check(not seen and not lines and home,'rejected mission moved')
        status='refused'
    elif not home:
        check(action is None and seen==[first],'nonreturn evidence')
        status='stopped'
    elif missing:
        check(seen==[first] and not action['order'],'partial status')
        status='returned'
    else:status='complete'
    check(mode!='normal' or status=='complete','incomplete normal')
    same(row,outcome=status,home=int(home),visits=len(seen),order='-'.join(map(str,seen)),
         pending='-'.join(map(str,missing)),events=n,grants=grants,stops=brakes,legs=leg_count,
         segments=j,distance=travelled,margin=margin,terminal=events[-1]['status'])
