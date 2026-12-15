"""Re-evaluate simulated receipts in queue order, or run fresh MuJoCo cases by request."""
import json,sys,subprocess
from pathlib import Path
from unittest.mock import patch
from functools import lru_cache
from s2r_unified import dispatch
from s2r_gapstudy.review import read,require,sha
from .queue_order import request,qualify
from .trial import HERE,PREV,PIN
from .grade import grade
from .edge_grade import score

def launch(root,site,late):
    b=root/('迟到' if late else '')
    subprocess.run(['bash',str(HERE/('edge.sh' if late else 'batch.sh')),str(b),'1',site],
        check=True,stdout=sys.stderr,stdin=subprocess.DEVNULL)

def equal(r,v):
    normal={k:'' if x is None else str(x) for k,x in r.items()}
    require(normal==v,'rerun changed')

@lru_cache(None)
def proof(site,k):
    late=k=='late'
    rows=read(HERE/('边界/迟到.csv' if late else '巡检/执行.csv'))
    r,=[q for q in rows if q['site']==site]
    base=HERE/('迟到' if late else '')/'试验/pauseC/4/ok'/site
    f=base/r['source']
    require(f.resolve().is_relative_to(base.resolve()) and f.name=='trace.npz'
        and sha(f)==r['trace'] and sha(next(base.rglob('*-rgb.npz')))==r['rgb_sha']
        and sha(base/'单穿/camera.npz')==r['clock_sha'] and sha(base/'单穿/unified.npz')==r['monitor'],'unverified case')
    case=json.loads((f.parent.parent/'case.json').read_text())
    meta=f.with_name('review.json')
    doc=json.loads(meta.read_text())
    require(case['site']==site and case['mode']==r['mode'] and case['decision']==sha(meta)
        and case['npz']==r['trace'] and doc['layout']==site,'metadata')
    if late:
        require(r['terminal']==doc['fault']==case['end']=='image_deadline'
            and r['fault_ms']=='35260' and not doc['checks'],'late receipt')
        return r,[]
    visits=[v for v in read(HERE/'巡检/到站.csv') if v['site']==site]
    require(case['end']==r['reason'] and sha(base/'单穿/pause.npz')==r['wait_sha']
        and all(sha(f.with_name('station'+v['station']+'.png'))==v['photo'] for v in visits),'visits')
    return r,visits

def execute(base,orders,allowed):
    require(sha(PREV/'SHA256SUMS')==PIN and orders and all(s in allowed and k in ('native','late','budget')
        for s,k in orders.items()),'unauthorized scope')
    def run(site):
        k=orders[site]
        if k=='native':
            q=dispatch.submit('native',[site],base)
            require(not q.get('error') and not q['authorized'] and len(q['results'])==1,'native')
            return dict(**q['results'][0],profile=k)
        r,visits=proof(site,k)
        if base is not None:
            launch(base,site,False)
            baseline,_,obs=grade((base,site,'pauseC'))
            orow,refs=proof(site,'budget')
            equal(baseline,orow)
            for x,y in zip(obs,refs,strict=True):equal(x,y)
            if k=='late':
                launch(base,site,True)
                equal(score((base,site,'pauseC',1)),r)
        ok=k=='budget' and qualify(site,r,visits)
        return dict(site=site,profile=k,device=False,provider=r['mode'],trace=r['trace'],
           terminal=r.get('terminal',r.get('reason')),qualified=int(ok),panels=len(visits),restarts=int(r.get('restarts',1)),
           approved=sum(int(v['within']) for v in visits),completed=int(r.get('complete',0)),
           unknown=int(bool(r.get('first_unknown_ms'))),fault_ms=int(r['fault_ms']) if r.get('fault_ms') else None)
    with patch.object(dispatch,'PROFILES',(*dispatch.PROFILES,'linkbudget')):
        out=dispatch.evaluate('linkbudget',list(orders),run)
    out.pop('rx20_hypothesis')
    return dict(out,orders=orders,fresh=base is not None,hypothetical_budget_ms=[45,20,50],
        shared_world=False,model_calls='scripted',native_uses_history=True)

def matrix(dest):
    sites=list(dispatch.plan()[1]);require(len(sites)==28,'inventory')
    dest.mkdir()
    from s2r_unified.audit import save as save_csv
    summary=[]
    def save(key,tags):
        x=execute(None,dict(zip(sites,tags,strict=True)),sites)
        require('error' not in x and not x['authorized'] and not x['device'] and not x['live_provider'],'error')
        with (dest/(key+'.json')).open('x') as f:print(json.dumps(x,indent=2,ensure_ascii=False),file=f)
        summary.append(dict(case=key,state=x['state'],executed=len(x['results']),
            last=x['results'][-1]['site'],reason=x['results'][-1]['terminal'],pending=len(x['pending']),
            approved=sum(r['approved'] for r in x['results']),sha256=sha(dest/(key+'.json'))))
        return x
    good=save('正常',['budget']*28)
    print('regular',good['state'],len(good['results']))
    actual=save('历史',['native']*28)
    require(actual['state']=='REVIEW' and actual['pending']==sites[1:],'history')
    count=0
    for j,s in enumerate(sites):
        q=save(s,['budget']*j+['late']+['budget']*(27-j))
        require(q['state']=='REVIEW' and q['pending']==sites[j+1:] and q['results'][-1]['terminal']=='image_deadline'
            and [r['site'] for r in q['results']]==sites[:j+1] and sum(r['approved'] for r in q['results'])==j*3,'queue')
        count+=1
    save_csv(dest,'摘要',summary)
    print('review',count)

if __name__=='__main__':
    mode,*args=sys.argv[1:]
    if mode=='matrix':matrix(Path(args[0]))
    else:
        require(mode in ('sequence','dispatch','schedule'),'command')
        allowed=list(dispatch.plan()[1])
        fresh=Path(args.pop(0)).absolute() if mode=='dispatch' else None
        if mode=='schedule':
            require(len(args)<=1,'one profile')
            args=[s+'='+(args[0] if args else 'native') for s in allowed]
        tasks=request(args,allowed)
        if fresh is not None:fresh.mkdir()
        q=execute(fresh,tasks,allowed)
        print(json.dumps(q,indent=2,ensure_ascii=False))
        sys.exit(2 if q.get('error') else 0 if q['state']=='COMPLETED' else 3)
