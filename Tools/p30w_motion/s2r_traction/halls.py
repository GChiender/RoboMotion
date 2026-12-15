"""Flat-room external challenge. Local LangGraph and simulated feedback only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from math import dist
import sys,json,gzip
import numpy as np
from s2r_rgb.unseen import footprint,scenes,extra,unseen,clear
from s2r_cycle.rooms import coupled,body,integrate
from s2r_contact import grade_transfer as gt
from .grid import require,sha,write,csv_out,apply,W,DEFAULT


def layouts():
    plans=[
        ('物流','输送带交接站','经过两条正交输送带的交接侧，再到短带末端',
         [13,11],[1.4,1.4],[[8,6],[11.6,9.6],[1.4,9.6]],
         [[2.8,3,9,4,1.2],[5,4,6,8,1.3],[10,5,10.8,8,1.3],[0,6,2.2,7,.6]]),
        ('能源','逆变器机房','沿对角通道在两组壁柜与独立机柜间换侧',
         [12,11],[1.4,5.4],[[8,9.6],[10.6,1.4],[4,6]],
         [[2.8,0,4.2,2.2,2],[3,8.6,4.4,11,2],[5.8,4.4,7,6.6,1.8],[9,5,12,6.6,2.2]]),
        ('市政','泵房检修岛','绕过双泵基座回到阀组后方的服务湾',
         [14,11],[1.4,1.4],[[12.6,9.6],[7,6.4],[1.4,9.6]],
         [[3,3,5.4,7.6,1.5],[8.6,3,11,7.6,1.5],[6,9.4,8,9.8,.8],[6.6,0,7.4,1.2,1.4]]),
        ('通信','光纤配线室','依次进入三个交错的半开放配线区',
         [12,12],[1.4,6],[[9,2],[5.8,10.6],[10.6,7]],
         [[3.4,0,4,6.4,2.2],[4,5.8,6,6.4,2.2],[7.6,5,8.2,12,2.2],[8.2,5,10,5.6,2.2],[1.8,8,4,9,1.2]]),
        ('冷链','冷库前室','从缓冲间经南北两个分开的门洞折返到装箱位',
         [13,10],[1.4,5],[[11.6,8.6],[11.6,1.4],[5,5]],
         [[3,2.8,3.6,7.2,3],[7.4,0,8,3.8,3],[7.4,6.2,8,10,3],[9.8,4,11.4,6,1.4],[4.8,7.2,6,8.4,1.2]]),
        ('测试','声学试验间','穿越双层回折隔板并在中间通道取证',
         [14,12],[1.4,1.4],[[9,5],[12.6,10.6],[5,8]],
         [[3,3,3.6,12,3],[3.6,3,7.4,3.6,3],[7,6,7.6,9,3],[10.4,0,11,8.6,3],[7.6,8.4,8.4,9,3]])]
    return [dict(id=f'P{i}',family=f,name=n,challenge=c,size=s,start=h,points=p,boxes=b)
            for i,(f,n,c,s,h,p,b) in enumerate(plans,43)]


def verify(new):
    rooms=scenes()+extra()+unseen()+new
    seen=set()
    rows=[]
    require(len(rooms)==48,'coverage')
    for i,s in enumerate(rooms,1):
        shape=footprint(s['size'],s['boxes'])
        require(shape not in seen,'duplicate')
        seen.add(shape)
        require(int(s['id'][1:])==i and len(s['points'])==3,'plan')
        points=[s['start'],*s['points'],s['start']]
        require(all(clear(s,p,p) for p in points),'blocked')
        detours=sum(not clear(s,p,q) for p,q in zip(points,points[1:]))
        counts,tasks=coupled.plan(s)
        p=s['start']
        distance=0.
        for _,q,_,inspect in tasks:
            if inspect:continue
            require(clear(s,p,q),'planned clearance')
            distance+=dist(p,q)
            p=q
        require(dist(s['start'],p)<1e-8 and sum(counts)==len(tasks)-3,'return')
        rows.append(dict(layout=s['id'],name=s['name'],family=s['family'],geometry=shape,
                         tasks=len(tasks),detours=detours,length_m=distance))
    return rows


class Rolling(gt.Lagged):
    def __init__(self,w):
        self.band=False
        self.ids=[w.model.geom(n+'_foot_0').id for n in ('FL','RL','FR','RR')]
        self.x,self.positions,self.elapsed=[],[],[]

    def capture(self,w):
        pass


def trial(job):
    scene,folder,key,(wh,p),scratch=job
    probe=[]
    def install(s):
        w,xml=body.install(s)
        if key!='sr9':
            require(list(wh)==list(gt.PARAM)==list(W),'unexpected model')
            gt.configure(w)
            apply(w.model,p)
            probe.append(Rolling(w))
        else:require(wh==[1.,0.,1.,0.,0.] and tuple(p)==DEFAULT,'baseline')
        return w,xml
    def step(w,cmd):return probe[0].step(w,cmd) if probe else integrate(w,cmd)
    with patch.object(coupled,'install',install),patch.object(coupled,'step',step):
        result=coupled.trial((scene,folder,True,'approach'))
    sid=scene['id']
    # Archive standard JSON beside the raw trajectory, preserving all receipts.
    path=folder/(sid+'.json.gz')
    with gzip.open(path) as f:log=json.load(f)
    require(log['result']==result,'result mismatch')
    write(folder/(sid+'_events.json'),log)
    path.rename(scratch/(key+'_'+path.name))
    return dict(model=key,**result,sha256=sha(folder/(sid+'.npz')))


def run(frozen,base,out,scratch):
    rooms=layouts()
    inventory=verify(rooms)
    params=json.loads(frozen.read_text())['models']
    seal=base/'验收证据/frozen.sha256'
    for line in seal.read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        require(sha(Path(name))==digest,'v5 changed')
    scratch.mkdir()
    out.mkdir()
    write(out/'design.json',dict(sha256=sha(Path(__file__)),lock=sha(frozen),old=sha(seal),
                                layouts=rooms,models={k:params[k] for k in ['sr9','wheel','contact']}))
    csv_out(out/'布局48.csv',inventory)
    jobs=[]
    for k in ['sr9','wheel','contact']:
        folder=out/k
        folder.mkdir()
        jobs.extend((s,folder,k,params[k],scratch) for s in rooms)
    with ProcessPoolExecutor(max_workers=9) as pool:rows=list(pool.map(trial,jobs))
    write(out/'results.json',rows)
    csv_out(out/'巡检.csv',[{k:v for k,v in row.items() if k not in ('images','refused')} for row in rows])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
