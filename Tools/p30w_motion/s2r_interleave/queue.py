"""Simulation-only replay or fresh offline physics. No device client."""
from pathlib import Path
import subprocess,sys,json
from functools import lru_cache
from unittest.mock import patch
from s2r_unified import dispatch
from s2r_unified.audit import require,save,sha,load
from s2r_gapstudy.review import read
from .clock import HERE
from .grade import score

from .planner import candidates,propose
PROFILES={'overlap15':('评估15','实跑15','run','overlap15'),'overlap10':('评估10','实跑10','run','overlap10')}
def parse(args,allowed):
    result={}
    for item in args:
        site,tag=item.split('=')
        if site in result or site not in allowed or tag not in (*PROFILES,'native'):
            raise ValueError('unknown or duplicate simulated mission')
        result[site]=tag
    if not result:raise ValueError('empty')
    return result

def equal(actual,record):
    require({k:str(v) if v is not None else '' for k,v in actual.items()}==record,'rerun changed')

@lru_cache(None)
def profile(tag,site):
    table,folder,_,_=PROFILES[tag]
    r,=[v for v in read(HERE/table/'执行.csv') if v['site']==site]
    visits=HERE/table/'到站.csv'
    stops=[v for v in read(visits) if v['site']==site] if visits.exists() else []
    require(r['arm']==tag,'wrong timing')
    root=HERE/folder/'试验/pauseC/4/ok'/site
    f,=root.rglob('trace.npz')
    case=load(f.parent.parent/'case.json')
    doc=load(f.with_name('review.json'))
    checks=load(next(root.rglob('*-contact.json')))['decisions']
    accepted=[z for z in checks if z['allow']]
    require(sha(f)==r['trace']==case['npz'] and sha(f.with_name('review.json'))==case['decision']
         and f.relative_to(root).as_posix()==r['source'] and r['mode']==case['mode'] and case['site']==site==doc['layout']
         and doc['issue'] is None and doc['hit'] is None and case['end']==r['reason']
         and int(r['complete'])==int(case['outcome']=='COMPLETED')
         and len(stops)==len(accepted) and len(checks)==len(stops)+int(r['pending_capture'])
         and len(checks)==len(doc['checks']) and sha(next(root.rglob('*-rgb.npz')))==r['rgb_sha']
         and sha(root/'单穿/unified.npz')==r['monitor'] and sha(root/'单穿/camera.npz')==r['clock_sha'],'receipt')
    for z,v in zip(accepted,stops,strict=True):
        require(z['decision']==int(v['ack']) and z['reason']=='matched' and z['slot']==int(v['station'])
               and sha(f.with_name('station'+v['station']+'.png'))==v['photo'],'station')
    require((not int(r['qualified']) or
            (not int(r['pending_capture']) and not doc['fault'] and r['complete']=='1' and r['reason']=='complete')),'inconsistent approval')
    return r,stops

def execute(orders,allowed,fresh=None):
    def run(site):
        tag=orders[site]
        if tag=='native':
            q=dispatch.submit('native',[site],fresh)
            require(not q.get('error') and not q['authorized'] and len(q['results'])==1,'native')
            return dict(**q['results'][0],timing=tag)
        r,stops=profile(tag,site)
        if fresh:
            _,folder,script,hz=PROFILES[tag]
            root=fresh/folder
            subprocess.run(['bash',str(HERE/(script+'.sh')),tag,str(root),'1',site],check=True,stdout=sys.stderr,
                           stdin=subprocess.DEVNULL)
            obs,cross,revisit=score((root,hz,site,'pauseC'))
            equal(obs,r)
            for x,y in zip(revisit,stops,strict=True):equal(x,y)
        return dict(**dispatch.receipt(site,'pauseC',r,stops,allowed),timing=tag,
                    pending_capture=int(r['pending_capture']))
    require(parse([s+'='+p for s,p in orders.items()],allowed)==orders,'invalid request')
    with patch.object(dispatch,'PROFILES',(*dispatch.PROFILES,'interleave')):
        out=dispatch.evaluate('interleave',list(orders),run)
    out.pop('rx20_hypothesis')
    return dict(out,orders=orders,shared_world=False,model_calls='scripted',fresh=fresh is not None,
                cameras='counterfactual',hardware_verified=False)


def matrix(dest,allowed):
    dest.mkdir()
    summary=[]
    def emit(key,orders):
        out=execute(orders,allowed)
        require(not out.get('error') and out['state'] in ('COMPLETED','REVIEW'),'unexpected queue error')
        p=dest/(key+'.json')
        with p.open('x') as f:print(json.dumps(out,ensure_ascii=False,indent=2),file=f)
        results=out['results']
        summary.append(dict(name=key,state=out['state'],planned=len(orders),executed=len(results),pending=len(out['pending']),
           last=results[-1]['site'],reason=results[-1]['terminal'],approved=sum(x['approved'] for x in results),
           uncertain=sum(x.get('pending_capture',0) for x in results),digest=sha(p)))
    for tag in ['native',*PROFILES]:
        emit(tag,dict.fromkeys(allowed,tag))
    for s in allowed:
        emit(s,{j:'overlap10' if j==s else 'overlap15' for j in allowed})
    emit('联合',dict(V702='overlap15',V720='overlap10',V703='overlap15'))
    windows=[]
    for minutes in range(1,301):
        p=propose(minutes)
        sites=p['order']
        require(p['estimated_minutes']<=minutes and set(sites).isdisjoint(p['deferred'])
                 and set(sites+p['deferred'])==set(allowed),'budget violation')
        windows.append(dict(minutes=minutes,estimated=p['estimated_minutes'],status=p['state'],jobs=len(sites),families=p['families'],
                  modes=','.join(p['modes']),timing=p['profile'],sites=','.join(sites)))
        if minutes in (15,30,60,90,120,180,240,300) and sites:emit(str(minutes)+'分',dict.fromkeys(sites,p['profile']))
    save(dest,'排班',windows)
    save(dest,'摘要',summary)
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
        if mode!='plan':
            from .long_check import admit,verify
            plan=admit(plan,verify())
        if mode!='auto' or plan['state']!='PROPOSED':
            print(json.dumps(plan,ensure_ascii=False,indent=2))
            sys.exit(0 if plan['state']=='PROPOSED' else 3)
        args=[x+'='+plan['profile'] for x in plan['order']]
    if mode=='schedule':
        require(len(args)<=1,'one profile only')
        args=[x+'='+(args[0] if args else 'native') for x in allowed]
    orders=parse(args,allowed)
    if fresh:fresh.mkdir()
    out=execute(orders,allowed,fresh)
    if plan:out['budget']=plan
    print(json.dumps(out,indent=2,ensure_ascii=False))
    sys.exit(2 if 'error' in out else 0 if out['state']=='COMPLETED' else 3)
if __name__=='__main__':main()
