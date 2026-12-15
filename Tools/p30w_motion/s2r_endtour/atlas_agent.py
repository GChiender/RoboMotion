"""Actual local Engine, scripted proposals, geometric action receipts. In-memory SQLite only."""
from contextlib import closing
from math import dist
from patrol30.dispatch import engine,tracing_context
from .atlas import (BODY,RADIUS,EPS,augment,check,goals,near,segment_margin,pairwise,clear)
from .atlas_sources import HERE,Path,digest

LABELS=(None,'checkpoint','blue_corner','front_desk')
def steps(order):
    for station in order:
        yield dict(skill='navigate',target=LABELS[station])
        yield dict(skill='inspect',target=LABELS[station])
    yield dict(skill='return_home')

def bindings():
    from sys import modules
    from patrol30 import dispatch,route
    from s2r_frontier import map_verify
    from s2r_recovery import layouts
    return {x.__name__:digest(Path(x.__file__)) for x in
      (engine,modules['interlocks'],modules['router'],modules['protocol'],dispatch,route,map_verify,layouts)}

def issue(site,mode,s,configs):
    planned=configs['normal']['result']
    fault=configs[mode]
    stations=goals(s)
    events=[]
    lines=[]
    visits=[]
    pos=stations[0]
    scene=s

    def episode(phase,design,interrupt):
        nonlocal scene,pos
        seq=list(steps(design['order']))
        cfg=dict(version='1.0',mission_id=f'atlas-{site}-{mode}-{phase}',robot='P30W',revision=1,route=seq)
        with closing(engine.Engine(cfg)) as flow,tracing_context(enabled=False):
            tag=dict(site=site,mode=mode,phase=phase,mission=flow.key)
            def tick(status,*,block=False,observed=False,cancel=False,feedback=None):
                n=len(events)
                at=250*n
                obs=dict(robot='P30W',event_id=f't{at}',kind='obstacle' if block else 'corridor',t_ms=at,
                      fresh=True,pose_ok=True,depth_ok=True,visible=True,person=False,occupied=block,
                      healthy=True,connected=True,estop=False,stopped=True)
                if observed:
                    # Synthetic local map check of the replacement corridor on every clock edge.
                    valid=all(near(scene,line)>=RADIUS-EPS for line in design['legs'])
                    obs.update(clearance_confirmed=valid,clearance_observed_ms=at,
                          clearance_source='corridor_range',clearance_clock='observation')
                proposal=dict(version='1.0',robot='P30W',request_id=f'{flow.key}:0:0:t{at}',
                          decision='EXECUTE',steps=seq)
                request=dict(obs=obs,models=[dict(name='local_rules',reply=proposal)])
                if cancel:request['operator']='cancel'
                if feedback:request['feedback']=feedback
                r=flow.step(request)
                check(r['offline'] and r['status']==status,(site,mode,n,r['status'],r['reason'],status))
                command=r.get('action',{})
                action=r.get('action_id','') if feedback is None else feedback['action_id']
                events.append(dict(**tag,n=n,t_ms=at,status=status,reason=r['reason'],cursor=r['cursor'],
                         effects=' '.join(r['effects']),blocked=int(block),range_ok=int(observed),cancel=int(cancel),
                         action_id=action,skill=command.get('skill',''),target=command.get('target',''),
                         x=pos[0],y=pos[1],receipt=int(feedback is not None),request_sha=engine.footprint(request)))
                if status=='ACCEPTED':
                    check(r['adapter']=='sim_wheel_legged' and 'EXECUTE' in r['effects'],'adapter')
                else:
                    check('EXECUTE' not in r['effects'],'unpermitted')
                if status in ('HOLD','CANCELLED'):check('STOP' in r['effects'],'no stop')
                return r
            def cancel():
                tick('HOLD',block=True)
                tick('CANCELLED',block=True,cancel=True)
            if interrupt and mode=='reject':
                scene=augment(s,fault['extra'])
                cancel()
                return
            if phase:
                # A new order inherits the obstructed condition, even after cancellation.
                tick('HOLD',block=True)
                tick('HOLD')
                for i in range(8):tick('HOLD',observed=True)
            tick('QUEUED',observed=bool(phase))
            leg=0
            for i,cmd in enumerate(seq):
                granted=tick('ACCEPTED')
                check(granted['action']==cmd and granted['cursor']==i,'unexpected action')
                station=LABELS.index(cmd.get('target'))
                goal=stations[station]
                action=granted['action_id']
                if cmd['skill']!='inspect':
                    path=design['legs'][leg]
                    check(path[0]==pos and path[-1]==goal,'continuity')
                    for h,(a,b) in enumerate(pairwise(path)):
                        margin=segment_margin(scene,a,b)
                        check(a==pos and margin>=RADIUS-EPS and clear(scene,a,b,RADIUS)
                             and dist(a,b)>0,'collision')
                        lines.append(dict(**tag,leg=leg,station=station,action_id=action,part=h,
                              x=a[0],y=a[1],u=b[0],v=b[1],length=dist(a,b),margin=margin,
                              body_clear=margin-BODY))
                        pos=b
                    leg+=1
                error=dist(pos,goal)
                check(error<EPS,'final position')
                fb=dict(robot='P30W',action_id=action,success=True,stopped=True,error_m=error,error_deg=0.)
                receipt=tick('COMPLETED' if i==len(seq)-1 else 'STEP_DONE',feedback=fb)
                check(receipt['feedback']==fb,'receipt')
                if cmd['skill']=='inspect':
                    visits.append(dict(**tag,action_id=action,station=station,n=len(events)-1,
                                      x=pos[0],y=pos[1],error=error))
                    if interrupt:
                        scene=augment(s,fault['extra'])
                        cancel()
                        return
            check(leg==len(design['legs']),'traversal')
    episode(0,planned,mode!='normal')
    if mode!='normal' and fault['result'] is not None:
        episode(1,fault['result'],False)
    home=int(pos==stations[0])
    order=[x['station'] for x in visits]
    missing=[i for i in (1,2,3) if i not in order]
    if mode=='reject':outcome='refused'
    elif home:outcome='complete' if not missing else 'returned'
    else:outcome='stopped'
    row=dict(site=site,mode=mode,outcome=outcome,home=home,visits=len(order),
            order='-'.join(map(str,order)),pending='-'.join(map(str,missing)),events=len(events),
            grants=sum(e['status']=='ACCEPTED' for e in events),stops=sum('STOP' in e['effects'] for e in events),
            legs=len({e['action_id'] for e in lines}),segments=len(lines),distance=sum(e['length'] for e in lines),
            margin=min((e['margin'] for e in lines),default=None),terminal=events[-1]['status'])
    return row,events,lines,visits
