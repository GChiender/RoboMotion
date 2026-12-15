"""Blind image-only fitting. No trajectory or odometry arrays are loaded."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .loc_frames import SITES,GROUPS,extract,save,require,sha,PRIOR,read
from .loc_search import NAMES,AXES,Search

def one(site):
    cases=[extract(site,g) for g in GROUPS]
    scene,anchor=cases[0]['scene'],cases[0]['nominal']
    require(all(c['nominal']==anchor and c['scene']==scene for c in cases),'common map')
    selected=[c for c in cases if c['targets'] is not None]
    if selected:search=Search(scene,anchor,[c['targets'] for c in selected])
    rows=[]
    i=0
    for c in cases:
        header=c['info']
        if c['targets'] is None:
            for key in NAMES:rows.append(dict(header,method=key))
        else:
            estimates=search.solve(i)
            for key,values in estimates.items():rows.append(dict(header,method=key,**values))
            i+=1
    print(site,[(r['group'],r['status']) for r in rows if r['method']=='joint5'],flush=True)
    return rows,[f for c in cases for f in c['clocks']]

def fit(folder,dev):
    if dev:
        results=[one('Z426')]
    else:
        with ProcessPoolExecutor(3) as pool:results=list(pool.map(one,SITES))
    poses=[r for item,_ in results for r in item]
    clocks=[r for _,item in results for r in item]
    if dev:
        prior=read(PRIOR/'正式/精化.csv')
        for r in poses:
            if r['method']=='grid1':
                choices=[q for q in prior if q['group']==r['group'] and q['power']=='1.25']
                best=max(choices,key=lambda q:float(q['score']))
                require(all(r[k]==float(best[k]) for k in AXES),'frozen single frame')
    folder.mkdir()
    save(folder/'匹配.csv',poses);save(folder/'帧时钟.csv',clocks)
    print('MATCH fit',len(poses),len(clocks),sha(folder/'匹配.csv'))
if __name__=='__main__':
    require(sys.argv[2] in ('dev','fixed'),'mode')
    fit(Path(sys.argv[1]),sys.argv[2]=='dev')
