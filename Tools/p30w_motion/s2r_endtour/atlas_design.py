"""Freeze original layouts, pairwise polylines and contingency plans."""
from .atlas import Plan,CASES,check,near,interventions,remedy,goals,RADIUS,EPS
from .atlas_sources import load,save,write,HERE,INDEX,DATABASE,GEOMETRY,digest,Path
import sys

def geometry(dest):
    rows,rooms=load()
    dest.mkdir()
    proposed={}
    alternatives=[]
    raw=[]
    def offers(site,mode,candidates,best):
        for c in candidates:
            alternatives.append(dict(site=site,mode=mode,order='-'.join(map(str,c['order'])),
                distance=c['distance'],connected=int(c['distance'] is not None),chosen=int(c==best)))
    def paths(site,mode,plan):
        for (x,y),line in sorted(plan.edges.items()):
            raw.append(dict(site=site,mode=mode,a=x,b=y,line=line))
    for j,r in enumerate(rows):
        k=r['site']
        s=rooms[k]
        a=Plan(s)
        best=a.best()
        check(best and all(x['distance'] is not None for x in a.candidates),'original connection '+k)
        offers(k,'normal',a.candidates,best)
        paths(k,'normal',a)
        marks=interventions(a,best)
        configurations={}
        for mode in CASES:
            if mode=='normal':
                result=best
            else:
                modified,result,options=remedy(a,best,mode,marks[mode])
                if mode=='detour':
                    offers(k,mode,options,result)
                    for trial in options:
                        points=(best['order'][0],*trial['order'],0)
                        for x,y,line in zip(points[:-1],points[1:],trial['legs'],strict=True):
                            raw.append(dict(site=k,mode=mode,a=x,b=y,line=line))
            configurations[mode]=dict(extra=marks[mode],result=result)
        proposed[k]=configurations
        if j%50==0 or j==len(rows)-1:print('geometry',j+1,k,flush=True)
    save(dest,'场景',rows)
    save(dest,'候选',alternatives)
    write(dest/'几何.json',rooms)
    write(dest/'连通.json',raw)
    write(dest/'预案.json',proposed)
    write(dest/'布局冻结.json',dict(database=DATABASE,map_sha=digest(GEOMETRY),plan=digest(HERE/'plan.md'),
         data={p.name:digest(p) for p in sorted(dest.iterdir())},source={p.name:digest(p) for p in
          (Path(__file__),Path(__file__).with_name('atlas.py'),Path(__file__).with_name('atlas_sources.py'))}))
if __name__=='__main__':geometry(Path(sys.argv[1]))
