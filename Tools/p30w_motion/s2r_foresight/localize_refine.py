"""Symmetric refinement of two solutions using image evidence only."""
from itertools import product
from pathlib import Path
import sys,csv
import numpy as np
from .localize import pose,Room,unit,LIGHTS
from .localize_input import extract,base,save,sha,require

def plans(d,shifts,attitude):
    for u,v,w in product(*shifts):
        x,y,r,h,p,k=d
        if attitude:h,p,k=h+u,p+v,k+w
        else:x,y,r=x+u,y+v,r+w
        if abs(x)<=100 and abs(y)<=100 and abs(r)<=5 and abs(h)<=20 and abs(p)<=2 and abs(k)<=2:
            yield (x,y,r,h,p,k)

def refine(room,anchor,im,values,branch):
    key=['dx','dy','yaw']
    d=tuple(float(values[branch+'_'+k]) for k in key)+(0.,0.,0.)
    target=unit(im)
    length=room.world[0]
    scores={}
    def rank(v):
        if v not in scores:scores[v]=float(unit(room.frame(pose(length,anchor,v),1))@target)
        return scores[v]
    for i,(att,bounds,steps) in enumerate([
        (True,(2,2,2),(10,1,1)),(False,(4,4,4),(5,5,.25)),
        (True,(3,3,3),(5,.25,.25)),(False,(3,3,3),(3,3,.125)),
        (True,(3,3,3),(2,.125,.125)),(False,(3,3,3),(1,1,.0625))]):
        shifts=[np.arange(-n,n+1)*step for n,step in zip(bounds,steps)]
        d=max(plans(d,shifts,att),key=rank)
        if i==1 and branch=='coarse':
            require(abs(rank(d)-float(values['best_score']))<1e-10,'first result')
    return dict(branch=branch,dx=d[0],dy=d[1],yaw=d[2],height=d[3],pitch=d[4],roll=d[5],score=rank(d),candidates=len(scores))

def main(folder):
    bank={g:extract(g) for g in base.GROUPS}
    require(sha(folder/'匹配.csv')=='ecbe1a3a8d8a3a74c0e397477b40a37bbe3ce2c3945068cb88a6107463a8c652','frozen choices')
    result=[]
    with (folder/'匹配.csv').open(encoding='utf-8-sig') as fp:
        for r in csv.DictReader(fp):
            key,scene,anchor,img,_=bank[r['group']]
            require(key['frame']==r['frame'],'same rear image')
            room=Room(scene,power=float(r['power']))
            for branch in ('coarse','alt'):
                result.append(dict(group=r['group'],power=r['power'],**refine(room,anchor,img,r,branch)))
    save(folder/'精化.csv',result)
    print('MATCH refined',len(result),sha(folder/'精化.csv'))

if __name__=='__main__':main(Path(sys.argv[1]))
