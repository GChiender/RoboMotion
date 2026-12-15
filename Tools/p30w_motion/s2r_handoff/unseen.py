"""Six additional layouts. Check occupancy under all orthogonal symmetries before physics."""
import math,sys
from pathlib import Path
from unittest.mock import patch
from . import routes as m,score
from .routes import g,sha,require,write,load,brake


def extra():
    old={**load(g.HISTORY),**g.rooms()}
    scenes=[
        ('标本库过渡间','标本保藏','穿过错列柜组的中间缺口',[8,7],[1.2,1.4],[[6.6,1.4],[4,3.8],[1.2,5.6]],
            [[2.4,2.8,3,5.6,1.9],[5.2,1.8,5.8,4.2,2.1],[4.2,5.2,6.4,5.8,1.4],[0,2.8,.4,4,1.2]]),
        ('陶艺窑炉间','陶瓷生产','绕两座窑台巡检高低机柜',[7,7],[1.4,1.2],[[5.6,1.4],[5.6,5.8],[1.4,4.8]],
            [[2.4,2.6,3.2,3.4,1.2],[3.8,3.6,4.6,4.6,1.3],[6.6,2.6,7,4.6,1.8],[2.8,6.4,4.4,7,2]]),
        ('钟表装配室','精密装配','由两端切入两排工作台之间',[8,7],[1.4,3.6],[[6.6,3.6],[3.6,6.2],[1.2,1.2]],
            [[2.4,2,5.8,2.6,.9],[2,4.6,5.4,5.2,.9],[7.4,2.2,8,4.6,1.7]]),
        ('机场行李提取厅','民航服务','经过转盘弯头和问询台转入侧廊',[8,8],[1.2,1.4],[[6.8,2.4],[6.4,6.6],[1.4,5.2]],
            [[2.4,2.8,4.6,3.8,.8],[4.6,2.8,5.4,5,.8],[2.4,5.2,3.6,6.4,1.1],[.2,3,.5,4,1]]),
        ('温控酒窖','酿造','沿靠墙木桶与中央瓶架之间交叉折返',[8,7],[1.4,5.6],[[6.6,4.4],[4,1.4],[1.4,3.2]],
            [[2.6,2.8,5.4,3.6,1.6],[2.6,4.2,3.4,4.8,1.1],[5,5.8,6.2,7,1.4],[0,1.4,.6,2.6,1.2]]),
        ('岩芯编录站','地质勘查','在取样台两侧分别核对编号后回到入库口',[7,8],[1.2,1.2],[[5.8,3.8],[3.4,6.6],[1.2,4.4]],
            [[2.6,2.4,4.6,3,.9],[2.6,3,3.2,5.4,.9],[4.4,4.6,5,5.6,1.1],[6.4,.4,7,2.4,1.8]])]
    items={}
    for i,(label,family,challenge,size,start,points,boxes) in enumerate(scenes,85):
        site=f'P{i}'
        items[site]=dict(id=site,name=label,label=label,family=family,challenge=challenge,size=size,
                         start=start,points=points,boxes=boxes,hash=g.footprint(size,boxes))
    allmaps={**old,**items}
    require(len(allmaps)==len({g.footprint(s['size'],s['boxes']) for s in allmaps.values()})==70,'distinct')
    for site,item in items.items():
        counts,tasks=g.sim.gc.plan(item)
        pts=[item['start']]+[t[1] for t in tasks if not t[3]]
        require(len(tasks)==sum(counts)+3 and len(tasks)<=48 and math.dist(pts[-1],pts[0])<1e-7 and
                all(g.clear(item,a,b) for a,b in zip(pts,pts[1:])),site)
    return items


def grid():
    return [(f'P{i}',s,p,v,'normal') for s in ('F','D') for i in range(85,91)
             for p in g.d.DYNAMICS for v in brake.MODES]


def main(parent,cam):
    g.d.offline()
    out=parent/'新图'
    items=extra()
    m.route.original(cam)
    jobs=grid()
    design=load(parent/'冻结.json')
    require(len(jobs)==len(set(jobs))==72 and len(load(parent/'运行.json'))==156,'count')
    for p in (Path(__file__),Path(score.__file__),m.TEST/'transfer.md'):
        design['files'][str(p.relative_to(g.ROOT))]=sha(p)
    for f,k in design['files'].items():require(sha(g.ROOT/f)==k,f)
    out.mkdir()
    write(out/'地图.json',items)
    design.update(grid=jobs,layout=sha(out/'地图.json'),candidate='ramp',
        source=sha(parent/'冻结.json'),prior=sha(parent/'任务.csv'))
    write(out/'冻结.json',design)
    for _,s,_,b,_ in jobs:(out/s/b).mkdir(parents=True,exist_ok=True)
    with m.ProcessPoolExecutor(16) as pool:
        result=list(pool.map(m.run,[(out,cam,*j) for j in jobs]))
    write(out/'运行.json',result)
    with patch.object(score,'jobs',grid):score.main(out,cam)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
