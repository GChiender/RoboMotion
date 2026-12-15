"""Rebuild each gate decision with the contact fixture and matching baseline photo."""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from .tour import HERE,BASE,IDS,ROUTES,plan,design,load,write,require,matrix,check_stop
from .agent import reference

def replay(folder):
    reference(BASE)
    baseline=matrix(BASE,plan(ROUTES[0]))
    require(set(baseline)==set(IDS) and {p.name for p in folder.iterdir()}=={j+'.json' for j in IDS},'coverage')
    providers=Counter()
    with TemporaryDirectory() as temp:
        for site in IDS:
            row=load(folder/(site+'.json'))
            spec,mode,r,entry=design(site)
            item=baseline[site]
            contact=row['contact']
            copy=Path(temp)
            write(copy/(site+'-contact.json'),contact)
            decision,checks=check_stop(BASE,site,(*item[:4],dict(entry,contact=row['digest']),copy),'ok',mode)
            require(row==dict(decision,device=False,authorized=False,reproduced=True,reference=r['source'],rgb=r['rgb'],
                review=r['log'],config=spec['station'],checks=checks,contact=contact),'tour receipt')
            require(decision['passed']==1 and decision['observed']==3 and
                all(x['packets']==2 and x['approved']==1 for x in checks),'votes')
            providers[mode]+=1
    require(providers==dict(gpt=16,hybrid=16),'branches')
    return dict(missions=32,stations=96,samples=192)

if __name__=='__main__':print('MATCH tour',replay(HERE/'全图签收'))
