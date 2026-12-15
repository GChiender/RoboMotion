"""Read the frozen route and receipt time. No use of pose measurements here."""
from pathlib import Path
from math import atan2
import sys,hashlib,csv,json
import numpy as np
from s2r_unseen.agent import MAIN,rows,base,sha,load,require
from .localize import latest,LIGHTS,search

def extract(g):
    r,=[v for v in rows(g)[0] if v['site']=='Z426']
    require(r['device']=='0' and r['reason']=='hold_timeout','source')
    p=MAIN/r['source']
    docpath=p.with_name('review.json')
    archive,=(MAIN/g).rglob('Z426-rgb.npz')
    for path,k in ((p,'trace'),(docpath,'log'),(archive,'rgb')):
        require(sha(path)==r[k],'digest '+k)
    doc=load(docpath)
    ev=next(v for v in doc['events'] if v['status']=='REVIEW')
    deadline=ev['ms']
    require(deadline==int(r['review_ms']) and ev['permit'] is False,'review')
    task=doc['tasks'][ev['index']]
    cfg=load(MAIN/g/'设计.json')['cases'][r['batch']]['cfg']
    scene=cfg['maps']['Z426']
    leg=cfg['closures']['Z426']['legs'][task[0]]
    n=leg.index(task[1])
    x,y=leg[n];a,b=leg[n-1]
    angle=atan2(y-b,x-a)
    require(n>0 and not task[3] and abs(angle-task[2])<1.e-12,'nominal task')
    with np.load(p,allow_pickle=False) as z:
        packets=z['pairs']
    serial=latest(packets,deadline)
    rear,=packets[(packets[:,0]==serial)&(packets[:,1]==1)]
    exposure,ready=rear[2:4]
    require(serial==ev['serial'] and int(exposure)==exposure and int(exposure)%100==96,'delivery')
    with np.load(archive,allow_pickle=False) as v:
        clock=v['clock']
        k,=np.flatnonzero((clock[:,0]==exposure+4)&(clock[:,1]==1))
        require(clock[k,3]==0,'rear invalid')
        image=v['rgb'][k]
    key=dict(group=g,task=ev['index'],review_ms=deadline,seq=serial,exposure_ms=int(exposure),
             ready_ms=float(ready),age_ms=deadline-int(exposure),frame=hashlib.sha256(image.tobytes()).hexdigest(),
             trace=r['trace'],rgb=r['rgb'],log=r['log'])
    return key,scene,(x,y,angle),image,p

def save(path,items):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(items[0]))
        wr.writeheader();wr.writerows(items)

def main(folder):
    data=[extract(g) for g in base.GROUPS]
    _,scene,anchor,_,_=data[0]
    require(len(data)==3 and all(item[1:3]==(scene,anchor) for item in data),'common anchor')
    results=[]
    for power in LIGHTS:
        batch=search(scene,anchor,[x[3] for x in data],power)
        results.extend(dict(**x[0],**r) for x,r in zip(data,batch,strict=True))
    folder.mkdir()
    save(folder/'匹配.csv',results)
    print('MATCH blinded',len(results),sha(folder/'匹配.csv'))

if __name__=='__main__':main(Path(sys.argv[1]))
