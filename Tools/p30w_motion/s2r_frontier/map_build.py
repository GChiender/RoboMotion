"""32 new static geometry holdouts. No scores, telemetry, perception or dynamics used."""
import json
from hashlib import sha256
from math import dist, gcd
from pathlib import Path

import numpy as np
from patrol30.mission import plan
from patrol30.route import clear, clearance
from s2r_rgb.maps import footprint

SOURCE = '视觉/停靠裕量01/全图/地图.json'
SOURCE_SHA = 'f3da5534fe52369e7258d1f1cb80cb412fbfcf598c6ae3f667a490bbf4e1254a'
# Dimensions fixed at 9 x 8 m. All geometry below uses 20 cm units.
# (family, label, task, height in units, floor rectangles x0,y0,x1,y1)
DESIGNS = [
 ('纸品生产','卷纸缓冲区','绕两侧短排与中央卷架',7,[(10,12,15,21),(24,10,33,14),(25,24,35,30)]),
 ('纸品生产','裁切平台','从分叉平台内外两侧通过',6,[(12,10,16,30),(16,18,28,22),(28,13,33,23)]),
 ('纸品生产','码垛区','避让三组错位托盘与边柜',5,[(9,10,15,15),(18,16,25,23),(29,23,35,30),(30,0,41,2)]),
 ('纸品生产','打包通道','绕贴墙长线与独立操作台',7,[(16,0,20,23),(20,19,25,23),(29,25,35,29)]),
 ('服装制造','布架通廊','从分开的上下布架间换侧',9,[(11,10,23,14),(17,25,34,29),(28,10,32,13)]),
 ('服装制造','缝纫机组','绕错开的长台和端部置物架',5,[(10,10,13,26),(24,14,28,30),(29,27,34,30),(0,18,2,23)]),
 ('服装制造','成衣复检间','通过对向工位端部的开口',6,[(11,13,20,17),(11,17,14,24),(24,24,34,28),(31,17,34,24)]),
 ('服装制造','熨烫房','在长台与两侧排风井之间穿行',8,[(13,18,31,23),(15,0,19,8),(25,32,29,40)]),
 ('医疗后勤','器械暂存室','绕中央十字柜及侧边小柜',9,[(20,11,24,29),(12,18,20,22),(24,18,34,22),(0,14,1,25)]),
 ('医疗后勤','耗材清点间','穿过双排阶梯货架与侧台',8,[(11,10,23,14),(17,14,23,17),(25,26,34,30),(0,23,5,26)]),
 ('医疗后勤','药筐周转站','通过两处分隔与短边工作台',7,[(0,12,18,15),(27,22,45,26),(16,27,19,31)]),
 ('医疗后勤','洗衣消毒房','沿围挡外缘绕行',10,[(12,10,15,29),(15,10,32,13),(29,13,32,27)]),
 ('车辆维保','轮胎架区','从双竖架与独立轮架换侧',8,[(10,15,13,30),(23,10,26,24),(32,10,35,15),(33,25,36,30)]),
 ('车辆维保','换油工位','绕斜向错开的三片设备基座',6,[(10,10,16,18),(16,14,24,22),(24,20,31,28)]),
 ('车辆维保','标定操作间','避让四个标定柱及侧边仪器',11,[(11,10,14,13),(30,10,33,13),(12,27,15,30),(30,25,33,28),(19,13,22,17)]),
 ('车辆维保','零件接驳廊','两面长柜之间有独立零件岛',6,[(0,10,12,13),(34,26,45,29),(20,17,26,22)]),
 ('展馆巡查','灯具展厅','绕放射状展板与竖柜',8,[(13,11,28,14),(19,14,23,24),(10,24,23,27),(31,20,34,28)]),
 ('展馆巡查','模型展厅','通过四个高低展台之间的通道',5,[(9,11,14,15),(23,9,34,13),(28,24,35,29),(11,24,17,30)]),
 ('展馆巡查','科技展廊','避让两片垂直墙与一块分隔牌',10,[(12,0,15,14),(31,28,34,40),(21,20,24,23)]),
 ('展馆巡查','年表走廊','通过中线展墙两端及一处支架',10,[(13,19,34,21),(13,21,17,29),(30,10,33,14)]),
 ('印刷加工','调墨台','穿过两个垂直短台之间的折角',6,[(11,12,16,22),(24,21,34,26),(32,26,34,30),(13,0,18,3)]),
 ('印刷加工','制版设备区','绕阶梯式设备与回收架',9,[(15,10,19,18),(19,14,24,23),(24,18,29,29),(34,20,36,26)]),
 ('印刷加工','检查灯箱间','避开两侧角柜和中央竖板',7,[(0,0,12,4),(32,36,45,40),(20,9,24,29),(24,25,29,29)]),
 ('印刷加工','覆膜冷却区','折返于异宽长短两条机组',8,[(12,10,17,30),(27,14,32,22),(32,14,35,17)]),
 ('园艺设施','种苗培育区','绕栽培架及两侧短托台',6,[(11,11,26,14),(21,24,34,28),(11,18,14,23),(31,14,34,18)]),
 ('园艺设施','灌溉配管间','绕过上下挡板',8,[(14,0,18,14),(26,26,32,40),(18,10,28,14),(15,26,26,29)]),
 ('园艺设施','盆栽装箱站','沿大小岛台换边检查',5,[(10,11,16,17),(26,11,34,19),(16,26,25,30)]),
 ('园艺设施','水培架走廊','绕连续阶梯形排架和短侧支架',9,[(12,9,17,18),(17,14,23,18),(23,14,27,30),(29,26,34,30)]),
 ('食品仓储','清分复核台','在错位的两个开口柜间选择通道',6,[(10,11,20,14),(17,14,20,18),(24,24,35,27),(24,27,27,30)]),
 ('食品仓储','配料周转间','绕过不同宽度的三座储料墩',10,[(10,11,16,19),(19,23,24,29),(29,10,34,17),(35,18,37,23)]),
 ('食品仓储','冷藏缓冲间','穿过三段隔墙的偏置门洞',11,[(0,17,15,21),(26,17,45,21),(15,21,18,29)]),
 ('食品仓储','周转箱清点区','沿两组叠架和三座离散小岛绕行',6,[(9,10,13,14),(14,17,18,21),(22,24,30,29),(31,14,35,19),(10,26,14,30)]),
]

def require(valid, what):
    if not valid:
        raise ValueError(what)


def shape_key(scene):
    """Ignore wall margins, translation, uniform scale and planar symmetries."""
    w,h = (round(u*10) for u in scene['size'])
    mask = np.zeros((h,w), dtype=bool)
    for box in scene['boxes']:
        x,y,r,t = (round(u*10) for u in box[:4])
        mask[y:t,x:r] = True
    ys,xs = mask.nonzero()
    if not len(xs):
        return b''
    mask = mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    cuts = list(mask.shape)
    for a in (mask,mask.T):
        cuts.extend((np.flatnonzero((a[1:]!=a[:-1]).any(axis=1))+1).tolist())
    k = gcd(*cuts)
    mask = mask[::k,::k]
    return min((m.shape, m.tobytes()) for a in (mask,mask[:,::-1])
               for m in (np.rot90(a,i) for i in range(4)))


def metric(values):
    return [u/5 for u in values]


def candidates(j):
    pts = list(map(metric,[(6,6),(39,6),(39,34),(6,34),(6,20),(39,20),(22,6),(22,34)]))
    orders = [(0,2,1,3),(4,5,7,6),(3,1,5,4),(0,5,3,7),(4,1,2,6),
              (0,1,3,2),(4,7,5,6),(1,7,0,2),(6,5,3,4),(7,1,4,5),(6,1,7,3),(7,2,6,3),(3,0,6,7),(1,7,3,6)]
    for n in range(len(orders)):
        ix = orders[(n+j)%len(orders)]
        yield [pts[k] for k in (ix[::-1] if j%2 else ix)]


def assess(s):
    counts,tasks = plan(s)
    route = [s['start']]+[t[1] for t in tasks if not t[-1]]
    stops = [s['start'],*s['points'],s['start']]
    length = sum(map(dist,route,route[1:]))
    blocked = sum(not clear(s,a,b) for a,b in zip(stops,stops[1:]))
    require(len(counts)==4 and sum(counts)+3==len(tasks) and dist(route[0],route[-1])<1e-7,'legs')
    require(all(clear(s,a,b) for a,b in zip(route,route[1:])),'clearance')
    return dict(tasks=len(tasks),length_m=round(length,6),blocked=blocked)


def generate(o: Path):
    data = (o/SOURCE).read_bytes()
    require(sha256(data).hexdigest()==SOURCE_SHA,'layout source changed')
    old = json.loads(data)
    prior = {footprint(s['size'],s['boxes']) for s in old.values()}
    require(len(prior)==len(old)==124,'prior coverage')
    shapes = {shape_key(s) for s in old.values()}
    out = {}
    for j,(family,label,challenge,height,boxes) in enumerate(DESIGNS):
        code = f'F{j+1:02}'
        solids = [metric((*b,height+i%3)) for i,b in enumerate(boxes)]
        mm = sum((r-x)*(t-y) for x,y,r,t in boxes)
        key = footprint([9,8],solids)
        s = dict(id=code,family=family,label=label,name=label,challenge=challenge,size=[9,8],
                 boxes=solids,hash=key,duplicate='',occupied_m2=mm/25)
        shape = shape_key(s)
        require(shape not in shapes and key not in prior,'repeated geometry '+code)
        shapes.add(shape)
        prior.add(key)
        for coords in candidates(j):
            if min(clearance(s,p) for p in coords)<.95:
                continue
            s.update(start=coords[0],points=coords[1:])
            try:
                score=assess(s)
            except ValueError as e:
                if str(e)!='no route':
                    raise
                continue
            if 14<=score['tasks']<=30 and score['length_m']<=32 and score['blocked']>=2:
                out[code]=s
                break
        else:
            raise ValueError('no itinerary '+code)
    require(len(out)==32,'new coverage')
    return out
