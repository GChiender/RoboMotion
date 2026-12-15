"""Offline dispatch of registered rooms only. Do not treat evidence replay as a continuous clock."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys,json
from s2r_interleave import queue as previous
from s2r_interleave.planner import propose as select,candidates
from .core import HERE,save,sha,require,read
from .grade import score
from .proof import inspect
from .dispatch import execute
from .permit import duration,screen_clock
from .clock import trace,path
PROFILES={k:('评估'+k,'实跑'+k,'run',k) for k in ('over','edge','fresh')}

@lru_cache(None)
def measured():
    path('fresh')
    stats=inspect(HERE/'实测')[1][0]
    rows=read(HERE/'评估fresh/执行.csv')
    require(len(set(r['site'] for r in rows))==len(rows)==32,'missing rooms')
    db={}
    for r in rows:
        previous.profile('fresh',r['site'])
        db[r['site']]=r
    return stats,db,trace('fresh')[-1]['front_ns']//1000000

def propose(minutes,must=()):
    p=select(minutes,must)
    require(p['state'] in ('PROPOSED','NO_BUDGET'),'room planner unavailable')
    return dict(p,profile='fresh',model_calls='scripted',transit=False)
def screen(p):
    stats,db,limit=measured()
    lengths=[int(db[s]['end_ms']) for s in p['order']]
    reasons=screen_clock(stats,lengths,p['minutes'],limit)
    if stats['changed_warm']:reasons.append('warm')
    reasons.extend(s for s in p['order'] if db[s]['qualified']!='1' or db[s]['complete']!='1')
    if len(lengths)>1:reasons.append('requires_continuous_runner')
    result=dict(p,pairs=stats['pairs'],late=stats['late'],changed=stats['changes'],reasons=reasons,
        duration_ms=duration(lengths),measured_ms=limit,sim_only=True)
    if reasons and p['state']=='PROPOSED':
        result.update(order=[],deferred=p['order']+p['deferred'],state='REVIEW')
    return result

def matrix(dest,allowed):
    dest.mkdir()
    summary=[]
    def emit(key,orders):
        out=execute(orders,allowed)
        require(not out.get('error') and out['state'] in ('COMPLETED','REVIEW'),'unexpected queue')
        p=dest/(key+'.json')
        with p.open('x') as f:print(json.dumps(out,ensure_ascii=False,indent=2),file=f)
        results=out['results']
        summary.append(dict(name=key,state=out['state'],planned=len(orders),executed=len(results),pending=len(out['pending']),
           last=results[-1]['site'],reason=results[-1]['terminal'],approved=sum(x['approved'] for x in results),
           uncertain=sum(x.get('pending_capture',0) for x in results),digest=sha(p)))
    for tag in list(PROFILES):
        emit(tag,dict.fromkeys(allowed,tag))
    for s in allowed:
        emit(s,{j:'over' if j==s else 'fresh' for j in allowed})
    emit('联合',dict(V702='edge',V720='over',V703='fresh'))
    windows=[]
    for minutes in range(1,301):
        p=propose(minutes)
        sites=p['order']
        require(p['estimated_minutes']<=minutes and set(sites).isdisjoint(p['deferred'])
                 and set(sites+p['deferred'])==set(allowed),'budget violation')
        gate=screen(p)
        windows.append(dict(measured_ms=gate['measured_ms'],duration_ms=gate['duration_ms'],minutes=minutes,estimated=p['estimated_minutes'],status=gate['state'],jobs=len(sites),
                ready=len(gate['order']),families=p['families'],modes=','.join(p['modes']),timing=p['profile'],
                sites=','.join(sites),blocked=','.join(gate['reasons'])))
        if minutes in (15,30,60,90,120,180,240,300) and sites:emit(str(minutes)+'分',dict.fromkeys(sites,p['profile']))
    save(dest/'排班.csv',windows)
    save(dest/'摘要.csv',summary)
    print(len(summary),summary[-1])

def main():
    mode,*args=sys.argv[1:]
    allowed=[s for s,*_ in candidates()]
    require(len(allowed)==28 and mode in ('matrix','schedule','sequence','dispatch','plan','auto','screen'),'syntax')
    if mode=='matrix':
        matrix(Path(args[0]),allowed)
        return
    fresh=Path(args.pop(0)).absolute() if mode in ('dispatch','auto') else None
    plan=None
    if mode in ('auto','plan','screen'):
        plan=propose(int(args[0]),args[1:])
        if mode!='plan':plan=screen(plan)
        if mode!='auto' or plan['state']!='PROPOSED':
            print(json.dumps(plan,ensure_ascii=False,indent=2))
            sys.exit(0 if plan['state']=='PROPOSED' else 3)
        args=[x+'='+plan['profile'] for x in plan['order']]
    if mode=='schedule':
        require(len(args)<=1,'one profile only')
        args=[x+'='+(args[0] if args else 'fresh') for x in allowed]
    orders=previous.parse(args,allowed)
    require(all(k in PROFILES for k in orders.values()),'unsupported clock')
    if fresh:fresh.mkdir()
    out=execute(orders,allowed,fresh)
    if plan:out['budget']=plan
    print(json.dumps(out,indent=2,ensure_ascii=False))
    sys.exit(2 if 'error' in out else 0 if out['state']=='COMPLETED' else 3)

if __name__=='__main__':
    with patch.multiple(previous,PROFILES=PROFILES,HERE=HERE,score=score):main()
