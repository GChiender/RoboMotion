"""Dispatch independent simulation rooms or replay their sealed receipts. Never send an external command."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys,json
from s2r_interleave import queue as previous
from s2r_interleave.planner import propose as select,candidates
from .factor import HERE,save,sha,require,read
from .grade import score
from .trace import inspect

PROFILES={k:('评估'+k,'实跑'+k,'run',k) for k in ('history','isolated')}

def blockers(measured,rows,sites):
    require(len(measured)==1 and measured[0]['pairs']==8074,'incomplete clock')
    x=measured[0]
    failed=[]
    if x['late']:failed.append('expired')
    if x['changes'] or x['crops']:failed.append('difference')
    if len({r['site'] for r in rows})!=len(rows):raise ValueError('duplicate')
    allowed={r['site'] for r in rows if r['qualified']==r['complete']=='1'}
    return failed+[s for s in sites if s not in allowed]

def decide(plan,reasons):
    result=dict(plan,reasons=reasons)
    if reasons and plan['state']=='PROPOSED':
        result.update(order=[],deferred=plan['order']+plan['deferred'],state='REVIEW')
    return result

@lru_cache(None)
def measured():
    from .clock import path
    path('isolated')
    item=inspect(HERE/'实测')[2][1][0]
    rows=read(HERE/'评估isolated/执行.csv')
    require(len(rows)==32,'missing rooms')
    for r in rows:previous.profile('isolated',r['site'])
    return [item],rows

def propose(minutes,must=()):
    # Only the choice of rooms comes from the inherited budget solver.
    p=select(minutes,must)
    require(p['state'] in ('PROPOSED','NO_BUDGET'),'room planner unavailable')
    return dict(p,profile='isolated',model_calls='scripted',transit=False)

def screen(p):
    m,rows=measured()
    return dict(decide(p,blockers(m,rows,p['order'])),pairs=m[0]['pairs'],late=m[0]['late'],changed=m[0]['changes'])

def execute(orders,allowed,fresh=None):
    return dict(previous.execute(orders,allowed,fresh),profile='sustained',simulation=True)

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
    for tag in ['native',*PROFILES]:
        emit(tag,dict.fromkeys(allowed,tag))
    for s in allowed:
        emit(s,{j:'history' if j==s else 'isolated' for j in allowed})
    emit('联合',dict(V702='isolated',V720='history',V703='isolated'))
    windows=[]
    for minutes in range(1,301):
        p=propose(minutes)
        sites=p['order']
        require(p['estimated_minutes']<=minutes and set(sites).isdisjoint(p['deferred'])
                 and set(sites+p['deferred'])==set(allowed),'budget violation')
        gate=screen(p)
        windows.append(dict(minutes=minutes,estimated=p['estimated_minutes'],status=gate['state'],jobs=len(sites),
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
        args=[x+'='+(args[0] if args else 'isolated') for x in allowed]
    orders=previous.parse(args,allowed)
    if fresh:fresh.mkdir()
    out=execute(orders,allowed,fresh)
    if plan:out['budget']=plan
    print(json.dumps(out,indent=2,ensure_ascii=False))
    sys.exit(2 if 'error' in out else 0 if out['state']=='COMPLETED' else 3)

if __name__=='__main__':
    with patch.multiple(previous,PROFILES=PROFILES,HERE=HERE,score=score):main()
