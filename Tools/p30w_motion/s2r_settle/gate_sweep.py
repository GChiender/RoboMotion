"""Offline dual-provider model-boundary and real local Engine. Synthetic evidence, no transport."""
from pathlib import Path
import sys,csv,json,hashlib
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from s2r_cycle import dispatch_cases as dc
from s2r_traction.hold_run import gc
from .gate_proof import example,local
from .rgb_read import put,write,require,digest

FAULTS=('absent','stale','future','source','clock','robot','site','occupied')
STAGES=('enqueue','start','running','receipt','next')
OTHER=('complete','blind_start','blind_run','blind_receipt','disconnect','fail_models',
       'held_finish','reset','interrupted','later_outage','occupancy_recover','late_queue','conflicting')
MAPS='c1fb7b959c13f466532da951942f90e994c1f90e27c85ef3a3670a07e122205c'
COUNTS='f75b5b067b51ce5022ffa9bb234ff4667bf261727b2f9960bc6f436159d2818e'

def faulty(site,t,reason):
    p=example(site,t)
    if reason=='absent':return None
    fields={'stale':dict(ms=t-1),'future':dict(ms=t+1),'source':dict(source='rgb'),
          'clock':dict(clock='wall'),'robot':dict(robot='P30'),'site':dict(site='other'),
          'occupied':dict(clear=False),'valid':{}}
    return dict(p,**fields[reason])

def run_case(site,counts,mode,case,fault='valid'):
    adapter=dc.dispatch
    with adapter.tracing_context(enabled=False),closing(adapter.Dispatch('p-'+site+'-'+mode,':memory:',counts)) as d:
        # Same Engine entry point as dispatch_cases. Dispatch.tick itself hard-codes local_rules.
        g=d._graph;timeline=[]
        cursor=0;selected='';active=None
        def step(t,want,problem='valid',fb=False,moving=False,online=True,error=.02,script=None):
            nonlocal cursor,selected,active
            old=cursor
            candidate=script or ('normal' if t==0 else 'disconnect')
            proposals=dc.providers(mode,candidate,g.key,d.steps)
            obs=local(faulty(site,t,problem),site,t,strict=not case.startswith('blind'))
            obs.update(robot='P30W',event_id=f't{t}',kind='obstacle' if obs['occupied'] else 'corridor',t_ms=t,
                fresh=True,pose_ok=True,depth_ok=True,connected=online,estop=False,stopped=not moving)
            request=dict(obs=obs,models=proposals)
            if fb:request['feedback']=dict(robot='P30W',action_id=active,success=True,stopped=not moving,
                                           error_m=error,error_deg=1.)
            z=g.step(request)
            state=json.loads(g.db.execute('select state from sessions where mission=?',(g.key,)).fetchone()[0])
            s=z['status'];effects=z['effects']
            require(want==s,f'{site} {case} {fault} {t} expected {want}, got {s} {z["reason"]}')
            require(state['cursor']==old+int(s in ('STEP_DONE','COMPLETED')),'cursor')
            require(('EXECUTE' in effects)==(s=='ACCEPTED'),'effect')
            if s in ('HOLD','REVIEW'):
                require('STOP' in effects and 'RESUME' not in effects,'veto')
            if s=='REVIEW':require('ALERT' in effects,'review')
            if s=='QUEUED':
                selected=z['model']['selected']
                preferred='local_script' if mode=='hybrid' else 'gpt_script'
                require(selected==preferred and state['queue']==d.steps,'route')
            if s=='ACCEPTED':
                require(z['action']==d.steps[old] and z['action_id']==f'{g.key}:0:{old}','action')
            if problem!='valid' and not case.startswith('blind'):
                require(s in ('HOLD','REVIEW') and cursor==state['cursor'] and 'model' not in z,'bypass')
            if s in ('STEP_DONE','COMPLETED'):
                require(z['feedback']['action_id']==active,'wrong feedback')
            cursor=state['cursor'];active=state['active']
            pending=int(state.get('pending_fb') is not None)
            timeline.append(dict(site=site,mode=mode,case=case,fault=fault,ms=t,proof=problem,receipt=int(fb),
                  online=int(online),suggestion=candidate,consulted=int('model' in z),selected=selected,
                  status=s,reason=z['reason'],effects='|'.join(effects),cursor=cursor,
                  queued=len(state['queue']),active=int(bool(active)),pending=pending))
            return pending

        if case=='enqueue':step(0,'HOLD',fault)
        elif case=='fail_models':
            step(0,'HOLD',script='disconnect')
        else:
            step(0,'QUEUED')
            if case=='complete':
                for j in range(len(d.steps)):
                    step(200+400*j,'ACCEPTED')
                    step(400+400*j,'STEP_DONE' if j<len(d.steps)-1 else 'COMPLETED',fb=True)
                require(cursor==len(d.steps),'completion')
            elif case=='start':step(200,'HOLD',fault)
            elif case=='blind_start':step(200,'ACCEPTED','absent')
            elif case=='late_queue':
                step(200,'HOLD','stale')
                for t in range(400,2400,200):step(t,'HOLD')
                step(2400,'ACCEPTED')
            else:
                step(200,'ACCEPTED')
                if case=='running':step(400,'HOLD',fault,moving=True)
                elif case=='receipt':require(step(400,'HOLD',fault,fb=True),'lost pending')
                elif case=='next':
                    step(400,'STEP_DONE',fb=True)
                    step(600,'HOLD',fault)
                elif case=='blind_run':step(400,'RUNNING','absent',moving=True)
                elif case=='blind_receipt':step(400,'STEP_DONE','absent',fb=True)
                elif case=='disconnect':
                    step(400,'REVIEW',online=False)
                    step(600,'REVIEW')
                elif case=='later_outage':step(400,'RUNNING',moving=True)
                elif case=='interrupted':
                    step(400,'HOLD','absent',moving=True)
                    step(800,'REVIEW')
                    step(1000,'REVIEW')
                elif case=='conflicting':
                    require(step(400,'HOLD','absent',fb=True),'receipt')
                    step(600,'REVIEW','absent',fb=True,error=.03)
                    step(800,'REVIEW')
                elif case in ('held_finish','reset','occupancy_recover'):
                    done=case!='occupancy_recover'
                    step(400,'HOLD','absent' if done else 'occupied',fb=done)
                    end=3800 if case=='reset' else 2600
                    for t in range(600,end,200):
                        pending=step(t,'HOLD','stale' if case=='reset' and t==1600 else 'valid')
                        require(bool(pending)==done,'pending changed')
                    require(not step(end,'STEP_DONE' if done else 'RUNNING'),'receipt still pending')
                    if not done:require('RESUME' in timeline[-1]['effects'],'resume')
                else:raise ValueError(case)
        return timeline

def run_site(job):
    site,counts=job
    out=[]
    for mode in dc.MODES:
        for case in STAGES:
            for fault in FAULTS:out.extend(run_case(site,counts,mode,case,fault))
        for case in OTHER:out.extend(run_case(site,counts,mode,case))
    return out

def routes(folder):
    p=folder/'全图制动01/地图.json';q=folder/'整场复核01/任务.csv'
    require(digest(p)==MAPS and digest(q)==COUNTS,'map inputs')
    with q.open(encoding='utf-8-sig') as stream:old=list(csv.DictReader(stream))
    rooms=json.loads(p.read_text());out=[]
    for k,m in sorted(rooms.items()):
        counts,tasks=gc.plan(dict(m,id=k,name=m['label']))
        route=dc.dispatch._route(counts)
        records=[v for v in old if v['layout']==k]
        require(len(records)==2 and all(v['geometry']==m['hash'] and int(v['tasks'])==len(tasks) for v in records),'count')
        for i,(act,task) in enumerate(zip(route,tasks,strict=True)):
            target=('checkpoint','blue_corner','front_desk','elevator')[task[0]]
            expect=dict(skill='return_home') if i==len(tasks)-1 else dict(
                   skill='inspect' if task[3] else 'navigate',target=target)
            require(act==expect,'task')
        out.append(dict(site=k,geometry=m['hash'],legs='|'.join(map(str,counts)),steps=len(tasks)))
    require(len(out)==len(set(r['geometry'] for r in out))==60,'map count')
    return out

def sweep(dest):
    layouts=routes(dest.parent)
    jobs=[(v['site'],list(map(int,v['legs'].split('|')))) for v in layouts]
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[r for rows in pool.map(run_site,jobs) for r in rows]
    last={}
    for r in records:last[r['site'],r['mode'],r['case'],r['fault']]=r
    require(len(last)==60*2*(len(STAGES)*len(FAULTS)+len(OTHER)),'inventory')
    dest.mkdir()
    write(dest/'routes.csv',layouts);write(dest/'events.csv',records);write(dest/'cases.csv',list(last.values()))
    summary={m:{c:dict(Counter(r['status'] for r in last.values() if r['mode']==m and r['case']==c))
            for c in (*STAGES,*OTHER)} for m in dc.MODES}
    put(dest/'summary.json',dict(python=sys.version.split()[0],architectures=dc.MODES,maps=MAPS,counts=COUNTS,
                  routes=len(layouts),cases=len(last),events=len(records),outcomes=summary))
    print(len(records),len(last),summary)
if __name__=='__main__':sweep(Path(sys.argv[1]))
