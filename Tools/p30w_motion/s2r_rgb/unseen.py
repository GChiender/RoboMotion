"""Six synthetic flat rooms P37–42. CLI runs only geometry and route planning."""
import json
import math

from patrol30.extra import extra
from patrol30.scenes import scenes
from patrol30.route import clear
from .maps import footprint, require


def unseen() -> list[dict]:
    plans = [
        ("农业温室", "育苗棚", "穿过高低错开的苗床间隙",
         [12, 10], [1.4, 1.4], [[10.6, 1.4], [10.6, 8.6], [1.4, 6]],
         [[3, 3, 4.2, 7.6, 1.1], [5.4, 2.8, 6.6, 5.2, 1.1], [8, 3, 9, 7.6, 1.1]]),
        ("医疗保障", "消毒物料分流区", "绕过伸至北墙的洁污分区隔板",
         [11, 10], [1.4, 1.6], [[9.6, 1.6], [8, 8.4], [2, 8.6]],
         [[5, 5.6, 5.4, 10, 2.4], [2.8, 3, 4.2, 4.6, 1], [7.4, 3.8, 9, 5.6, 1.4]]),
        ("轨道交通", "检票闸机侧厅", "绕开成列闸机和独立票亭",
         [13, 10], [1.4, 5], [[6.8, 5], [11.6, 8.6], [11.6, 1.4]],
         [[3.6, 2, 5, 2.6, 1.2], [3.6, 3, 5, 3.6, 1.2], [3.6, 6.4, 5, 7, 1.2],
          [3.6, 7.4, 5, 8, 1.2], [8.4, 3.4, 10, 6.4, 2.2]]),
        ("文博展陈", "环岛展厅", "从长展台转入中央展柜之间再返回",
         [12, 11], [1.4, 1.4], [[10.6, 2], [5.8, 5.4], [2, 9.6]],
         [[3.2, 3, 4.4, 7.6, 1.2], [7.6, 3.4, 9, 7.8, 1.5], [5.2, 7, 6.4, 8, 1]]),
        ("体育场馆", "器械训练馆", "从器械侧边折返至场边记录区",
         [11, 9], [1.4, 1.4], [[9.6, 1.4], [1.4, 4.4], [9.6, 7.6]],
         [[3.4, 3.2, 5, 4, 1.2], [6, 4.6, 7.8, 5.4, 1.2], [4, 7.4, 5.4, 9, 1.8]]),
        ("环保回收", "分类压缩站", "从压缩机外侧进入两道围挡之间",
         [12, 12], [1.4, 2], [[10.6, 2], [6.4, 8], [1.4, 10.6]],
         [[4, 7.2, 4.6, 12, 2], [8, 7.2, 8.6, 12, 2], [5.4, 3.4, 7.4, 4.8, 2.1],
          [0, 5.4, 2.2, 6.4, 1.1]]),
    ]
    return [dict(id=f'P{i}', family=f, name=n, challenge=c, size=s, start=h, points=p, boxes=b)
            for i, (f,n,c,s,h,p,b) in enumerate(plans,37)]


def preflight(layouts):
    from patrol30.coupled import plan
    seen = {footprint(r['size'], r['boxes']) for r in scenes()+extra()}
    require(len(seen) == 36, 'original baseline')
    require([r['id'] for r in layouts] == [f'P{i}' for i in range(37,43)], 'suite IDs')
    rows = []
    for r in layouts:
        digest = footprint(r['size'], r['boxes'])
        require(digest not in seen, 'duplicate geometry')
        seen.add(digest)
        home = r['start']
        points = [home, *r['points'], home]
        require(len(points)==5 and all(abs(v*5-round(v*5))<1e-8 for p in points for v in p), 'point grid')
        require(all(b[4]>0 for b in r['boxes']), 'height')
        detours = sum(not clear(r,p,q) for p,q in zip(points,points[1:]))
        counts, tasks = plan(r)
        moves = [(tuple(p), h) for _,p,h,inspect in tasks if not inspect]
        require(len(moves)==len(set(moves))==sum(counts)==len(tasks)-3 and len(tasks)<=48, 'task sequence')
        turns, lengths = [], []
        start, heading = home, 0.
        for p,h in moves:
            require(clear(r,list(start),list(p)), 'route clearance')
            lengths.append(math.dist(start,p))
            turns.append(abs(math.degrees(math.remainder(h-heading, 2*math.pi))))
            start, heading = p,h
        require(math.dist(start,home)<1e-8 and max(lengths)>1.1, 'home and crossing')
        require(detours or max(turns)>=90, 'turn or detour')
        rows.append(dict(id=r['id'], family=r['family'], name=r['name'], footprint=digest,
                         tasks=len(tasks), legs=counts, detours=detours, max_turn_deg=max(turns),
                         longest_m=max(lengths), first_m=lengths[0], distance_m=sum(lengths)))
    return rows


if __name__ == '__main__':
    print(json.dumps(preflight(unseen()), ensure_ascii=False, indent=2))
