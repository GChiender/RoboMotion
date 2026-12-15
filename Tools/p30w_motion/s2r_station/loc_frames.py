"""Read only the planned anchor, event clock, delivery fields and RGB for estimation."""
import json,csv,hashlib
from pathlib import Path
from math import atan2
import numpy as np
from s2r_foresight import agent
from s2r_foresight.agent import GROUPS,sha,require,load
from s2r_unseen import agent as old
from .loc import select,target,Reject

SITES=['J'+str(i) for i in range(533,541)]
HOME=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_station/loc'
PRIOR=HOME.parents[1]/'task_p30w_s2r_foresight/localize'

def save(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def extract(site,g):
    require(site in SITES+['Z426'] and g in GROUPS,'job')
    root=old.MAIN if site=='Z426' else agent.MAIN
    jobs=old.rows(g)[0] if site=='Z426' else agent.rows(root,g)[0]
    job,=[r for r in jobs if r['site']==site]
    p=root/job['source']
    docpath=p.with_name('review.json')
    archive,=(root/g).rglob(site+'-rgb.npz')
    for path,k in ((p,'trace'),(docpath,'log'),(archive,'rgb')):require(sha(path)==job[k],'source '+k)
    cfg=load(root/g/'设计.json')['cases'][job['batch']]['cfg']
    leg=cfg['closures'][site]['legs'][2]
    x,y=leg[4];a,b=leg[3]
    nominal=(x,y,atan2(y-b,x-a))
    scene=cfg['maps'][site]
    result=dict(site=site,group=g,review_ms=None,last_seq=None,status='no_review',task=None,
                trace=job['trace'],log=job['log'],rgb=job['rgb'])
    data=dict(info=result,scene=scene,nominal=nominal,path=p,clocks=[],images=None,targets=None)
    doc=load(docpath)
    event=next((e for e in doc['events'] if e['status']=='REVIEW'),None)
    if event is None:return data
    entry=doc['tasks'][event['index']]
    result.update(review_ms=event['ms'],last_seq=event['serial'],task=event['index'])
    if entry[0]!=2 or entry[1]!=[x,y] or entry[3] or abs(entry[2]-nominal[2])>1.e-10:
        result['status']='anchor'
        return data
    with np.load(p,allow_pickle=False) as z:pairs=z['pairs']
    try:
        received=select(pairs,event['ms'])
        require(received[-1,0]==event['serial'],'event')
        with np.load(archive,allow_pickle=False) as f:
            clock=f['clock'];rgb=f['rgb']
            images=[]
            for serial,_,stamp,arrived,flag,_ in received:
                k,=np.flatnonzero((clock[:,0]==stamp+4)&(clock[:,1]==1))
                require(clock[k,3]==flag==0 and clock[k-1,1]==0 and clock[k-1,0]==stamp+4,'frame')
                im=rgb[k].copy()
                images.append(im)
                data['clocks'].append(dict(site=site,group=g,serial=int(serial),review_ms=event['ms'],rear_ms=int(stamp),
                    delivered_ms=arrived,age_ms=event['ms']-int(stamp),delivery_lag_ms=arrived-stamp,front=int(clock[k-1,3]),
                    rear=int(flag),sha256=hashlib.sha256(im.tobytes()).hexdigest()))
        data.update(images=np.stack(images),targets=target(images))
        result.update(status='available',coherence=float(np.min(data['targets']@data['targets'].T)))
    except Reject as e:result['status']=str(e)
    return data
