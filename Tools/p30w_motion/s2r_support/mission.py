"""Repeat physical missions independently. Then move a failing item along a simulated queue."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
from unittest.mock import patch
from tempfile import TemporaryDirectory
from s2r_gapstudy import dispatch as sequence
from s2r_gapstudy.review import TAGS,dispatch,queue,read,require
from s2r_unified import resume_check
from s2r_unified.audit import save
from .plant import HERE,sha,PARENT,PIN

def grade(job):
    root,site=job
    base=dispatch.HOME/'恢复/巡检'
    actual,cross,stops=resume_check.score(root,site,'pauseC')
    for table,items in [('等帧',[actual]),('横穿',[cross]),('到站',stops)]:
        prior=[r for r in read(base/(table+'.csv')) if r['profile']=='pauseC' and r['site']==site]
        def clean(r):return {k:('' if v is None else str(v)) for k,v in r.items()}
        require(prior and prior==list(map(clean,items)),'changed '+table+' '+site)
    return actual,stops

def physics(root,dest):
    require(sha(PARENT/'SHA256SUMS')==PIN,'parent')
    with ProcessPoolExecutor(6) as pool:
        pairs=list(pool.map(grade,[(root,s) for s in dispatch.SITES]))
    rows=[a for a,_ in pairs]
    visits=[v for _,stops in pairs for v in stops]
    require(len(rows)==len(set(r['shape_sha256'] for r in rows))==32 and
            len({r['trace'] for r in rows})==32 and len(visits)==96,'coverage')
    dest.mkdir()
    save(dest,'复跑',rows);save(dest,'到站',visits)
    print('MuJoCo',len(rows),len(visits),sum(int(x['within']) for x in visits),Counter(r['mode'] for r in rows))

def matrix(dest):
    require(sha(PARENT/'SHA256SUMS')==PIN,'parent')
    accepted=list(dispatch.plan()[1])
    require(len(accepted)==len(set(accepted))==28 and set(accepted)<set(dispatch.SITES),'eligibility')
    actual_submit=dispatch.submit
    actual_queue=queue
    # Only memoize prior file verification, never the queue state or order.
    @lru_cache(None)
    def get(s,k):
        q=actual_queue(k,[s]) if k in TAGS else actual_submit(k,[s],None)
        require(not q.get('error') and not q['authorized'] and not q['device'] and not q['live_provider'] and
                q['results'][0]['site']==s and q['state']==('COMPLETED' if k=='pauseC' else 'REVIEW'),(s,k,q))
        return q['results'][0]
    invoked=[]
    def fetch(k,sites,new=None):
        require(new is None and len(sites)==1,'scope')
        invoked.append((sites[0],k))
        return {'results':[dict(get(sites[0],k))]}
    rows=[]
    def test(sites,index,tag):
        mapping={s:(tag if j==index else 'pauseC') for j,s in enumerate(sites)}
        invoked.clear()
        p=sequence.execute(mapping)
        n=len(sites) if index is None else index+1
        require('error' not in p and not any(p[key] for key in
            ['live_provider','device','authorized','fresh','shared_world','transit']) and p['simulation'] and
            p['state']==('COMPLETED' if index is None else 'REVIEW') and p['planned']==sites and
            p['pending']==sites[n:] and invoked==list(mapping.items())[:n] and
            [r['site'] for r in p['results']]==sites[:n],'wrong order')
        last=p['results'][-1]
        ok=sum(int(r['approved']) for r in p['results'])
        require(ok==(n if index is None else n-1)*3 and
            all(r['experiment']==mapping[r['site']] and r['device'] is False for r in p['results']),'results')
        rows.append(dict(profile=tag,first=sites[0],last=last['site'],provider=last['provider'],
            position=n,approved=ok,pending=len(p['pending']),reason=last['terminal'],state=p['state'],
            trace=last['trace'],invoked=','.join(x for x,k in invoked),held=','.join(p['pending'])))
    # Reuse the initial verified site list instead of hashing the same database on every receipt.
    with patch.object(dispatch,"plan",lambda:(None,accepted)),patch.object(sequence,"queue",fetch),patch.object(dispatch,"submit",fetch):
        test(accepted,None,'pauseC');test(accepted[::-1],None,'pauseC')
        for tag in (*TAGS,'native'):
            for j in range(len(accepted)):test(accepted,j,tag)
    require(get.cache_info().currsize==168 and len(rows)==142,'coverage')
    dest.mkdir()
    save(dest,'队列',rows)
    print('queues',Counter(r['state'] for r in rows),get.cache_info())

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='matrix':matrix(Path(sys.argv[2]))
    elif mode=='physics':physics(*map(Path,sys.argv[2:]))
    else:raise ValueError('unknown command')
