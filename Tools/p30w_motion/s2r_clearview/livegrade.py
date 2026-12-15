"""Verify every live image against both the integrated pose and delivery log."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from . import live,grade
from .experiment import sha,load,write,old,require
from .feed import pose_clock

def verify(arg):
    root,d,item=arg
    s,k,v,z=item['spec']
    j=['standard','medium',s,'avoid_'+k,'lookout']
    require(j==item['rec']['job'],'wrong case')
    a=root/'_'.join(map(str,item['spec']))
    require(sha(a/'图像.npz')==item['film'] and sha(a/'消息.json')==item['packets'],'hash')
    stream=load(a/'消息.json')
    with patch.object(grade.metrics,'packets',lambda *_:iter(stream)):
        row,agent,pics=grade.job(a/'三维',d,item['rec'])
    c=d['cfg']['conditions'][j[3]][s]
    film=live.Film(s,c,v,z)
    try:
        with np.load(a/row['source']) as path,np.load(a/'图像.npz') as photos:
            plant=path['plant'];q=photos['q'];dig=photos['frame']
            require(len(stream)==len(dig)==len(q) and q.shape[1]==23 and np.isfinite(q).all(),'recording')
            order=[int(film.r.m.joint(n).qposadr[0]) for n in path['axis']]
            require(tuple(order)==film.r.order,'axes')
            ticks=np.array([pose_clock(-120+50*i) for i in range(len(q))])
            require(ticks[-1]<=row['end_ms'] and row['end_ms']-ticks[-1]<=80,'coverage')
            idx=ticks[ticks>0]//20-1
            np.testing.assert_array_equal(plant[idx,:7],q[ticks>0,:7])
            np.testing.assert_array_equal(plant[idx,13:29],q[ticks>0][:,order])
            for t,pose in zip(ticks,q):film.capture(int(t),pose)
            require([list(x) for x in film.out]==stream and [h for _,h in film.photos]==dig.tolist(),'pixels')
    finally:film.r.render.close()
    row.update(deg=v,detector=z,exposures=len(stream),uncertain=sum(x[-1]!='ok' for x in stream),
               warnings=sum(x[3] for x in stream),first_warning=next((x[2] for x in stream if x[3]),None),
               film=item['film'],packets=item['packets'],provider=agent['provider'],station_count=len(pics),scripted=1)
    row['source']=str(Path(root.name)/a.name/row['source'])
    print(s,k,v,z,len(stream),row['reason'],row['passed'],flush=True)
    return row

def score(root,out,n):
    cfg=load(root/'设计.json')
    require(cfg==dict(inputs=live.pins(),device=False,settings=live.matrix.stamps(),jobs=live.specs(),base=live.exp.pins()),'design')
    entries=load(root/'回执.json')
    require([i['spec'] for i in entries]==cfg['jobs'],'sequence')
    d=live.matrix.cases()[0]['standard']
    with ProcessPoolExecutor(n) as pool:
        rows=list(pool.map(verify,[(root,d,item) for item in entries]))
    out.mkdir()
    grade.prior.csv_out(out/'成像.csv',rows)
    write(out/'复算.json',dict(device=False,source=sha(root/'回执.json'),images=sum(r['exposures'] for r in rows),csv=sha(out/'成像.csv')))
if __name__=='__main__':score(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
