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

PROFILES={'high':('三十','正式','batch',30),'half':('十五','半速','half',15),'v10':('候选','代入','measured','v10')}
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
    stops=[v for v in read(HERE/table/'到站.csv') if v['site']==site]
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
            subprocess.run(['bash',str(HERE/(script+'.sh')),str(root),'1',site],check=True,stdout=sys.stderr,
                           stdin=subprocess.DEVNULL)
            obs,cross,revisit,dup=score((root,hz,site,'pauseC'))
            equal(obs,r)
            for x,y in zip(revisit,stops,strict=True):equal(x,y)
        return dict(**dispatch.receipt(site,'pauseC',r,stops,allowed),timing=tag,
                    pending_capture=int(r['pending_capture']))
    require(parse([s+'='+p for s,p in orders.items()],allowed)==orders,'invalid request')
    with patch.object(dispatch,'PROFILES',(*dispatch.PROFILES,'rate')):
        out=dispatch.evaluate('rate',list(orders),run)
    out.pop('rx20_hypothesis')
    return dict(out,orders=orders,shared_world=False,model_calls='scripted',fresh=fresh is not None,
                cameras='counterfactual',hardware_verified=False)

def main():
    allowed=list(dispatch.plan()[1])
    mode,*args=sys.argv[1:]
    require(len(allowed)==28 and mode in ('matrix','schedule','sequence','dispatch'),'syntax')
    if mode=='matrix':
        dest=Path(args[0])
        dest.mkdir()
        summary=[]
        def emit(key,orders):
            out=execute(orders,allowed)
            require(not out.get('error') and out['state'] in ('COMPLETED','REVIEW'),'unexpected queue error')
            p=dest/(key+'.json')
            with p.open('x') as f:print(json.dumps(out,ensure_ascii=False,indent=2),file=f)
            results=out['results']
            summary.append(dict(name=key,state=out['state'],executed=len(results),pending=len(out['pending']),
               last=results[-1]['site'],reason=results[-1]['terminal'],approved=sum(x['approved'] for x in results),
               uncertain=sum(x.get('pending_capture',0) for x in results),digest=sha(p)))
        for tag in ['native',*PROFILES]:
            emit(tag,dict.fromkeys(allowed,tag))
        for s in allowed:
            emit(s,{j:'high' if j==s else 'v10' for j in allowed})
        emit('连续',dict(V702='v10',V720='high',V703='v10'))
        save(dest,'摘要',summary)
        print(len(summary),summary[-1])
        return
    fresh=Path(args.pop(0)).absolute() if mode=='dispatch' else None
    if mode=='schedule':
        require(len(args)<=1,'one profile only')
        args=[x+'='+(args[0] if args else 'native') for x in allowed]
    orders=parse(args,allowed)
    if fresh:fresh.mkdir()
    result=execute(orders,allowed,fresh)
    print(json.dumps(result,indent=2,ensure_ascii=False))
    sys.exit(2 if 'error' in result else 0 if result['state']=='COMPLETED' else 3)
if __name__=='__main__':main()
