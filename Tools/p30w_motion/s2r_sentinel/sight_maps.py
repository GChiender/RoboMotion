"""Offline pinned layout census. One representative crossing per original route."""
import csv
import json
import sys
from pathlib import Path
from collections import Counter

from patrol30 import route
from s2r_recovery.layouts import footprint
from s2r_rgb.inputs import require, sha
from .sight_field import first, flank, profile

ROOT = Path(__file__).resolve().parents[3]
DATA = (Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z')
CAT = ROOT/'unit_tests/task_p30w_s2r_reserve/main/环境目录.csv'
OTHER = DATA/'视觉/绕行观察01/路线/both/设计.json'
PINS = {
    CAT: '8989e7cce9f5f2fc8ebf6ca19dad5d2a30b47c6d90f8b18ad9e76a1c5d8e89cd',
    OTHER: '6f6d81cc6ebca411c96dd4295f2dfac24547c76f42de24d016b6c8212fd93c33',
    DATA/'视觉/交付余量01/地图/地图.json': '6f1f8cfd0f7bb21f03a00c604da4b0ee4d743738fcb5d13e65e1393df419e107',
    DATA/'视觉/停车航向01/双地面/设计.json': '32acfec69e56a30e96b925ff400196f05707113883e4b51a38b5b36c5ce05ea8',
    DATA/'视觉/停车航向01/提前修正/simA/sync100/late/45/normal/normal/bounded/地图.json':
        '9e4b2c479fb36a62e600945292b317297981fd5059f1bbb1e795e8e2ae98f4c5',
    DATA/'视觉/横穿余量01/地图/地图.json': '686c1fab324d3c4be9b5bb8d54dd0ac571c420175e9bae783ba49df383ca857e',
}


def design():
    require(sha(OTHER) == PINS[OTHER], 'detour modified')
    return json.loads(OTHER.read_text())


def records(scene, selection, cfg=None):
    site = scene['id']
    for side, key in ((1,'avoid_plus'),(-1,'avoid_minus')):
        row = dict(site=site, family=scene['family'], grid_cm=footprint(scene), side=side,
                   from_side='右' if side==1 else '左', condition=key if cfg else 'original')
        if not selection:
            yield dict(row, status='no_route' if cfg else 'no_valid_segment')
            continue
        index, p, q = selection
        view = dict(scene, start=p)
        old = cfg['conditions']['matched'][site] if cfg else {}
        c = flank(view, [q], old, side)
        if cfg:
            require(c == cfg['conditions'][key][site], 'changed coordinates '+site)
        yield dict(row, status='ok', segment=index, start_x=p[0],start_y=p[1], end_x=q[0], end_y=q[1],
                   anchor_x=c['anchor'][0], anchor_y=c['anchor'][1], heading_rad=c['anchor'][2],
                   distance=c['distance'], line_offset=c['line_offset'], **profile(view, c))


def detours(cfg):
    for site, item in sorted(cfg['closures'].items()):
        scene = cfg['maps'][site]
        legs = item['legs']
        choice = (1,scene['start'],legs[0][0]) if legs else None
        yield from records(scene,choice,cfg)


def original():
    data = {}
    with CAT.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            p = DATA/row['source']
            if p not in data:
                require(p in PINS, 'unexpected layout')
                content = json.loads(p.read_text())
                data[p] = content.get('sites',content)
            scene = {'id':row['site'], **data[p][row['site']]}
            require(footprint(scene)==row['grid_cm'] and scene['id']==row['site']
                    and scene['family']==row['family'], 'catalog mismatch '+row['site'])
            yield from records(scene,first(scene,route.itinerary(scene)))


def stats(rows):
    ok = [r for r in rows if r['status']=='ok']
    counts = Counter(r['site'] for r in rows)
    require(all(n==2 for n in counts.values()), 'missing side')
    metrics = ('space_ms','los_ms','cone_ms','front_first_ms','front_ms','range_ms','range_margin_ms',
               'front_margin_ms','fused_ms','wait25_ms','wait50_ms','v10_ms','v15_ms')
    bands = (100,260,500,680,900,1400)
    return dict(maps=len(counts),families=len({r['family'] for r in rows}),directions=len(rows),
                status=Counter(r['status'] for r in rows),
                rejected_sites=sorted({r['site'] for r in rows if r['status']!='ok'}),
                first_segment=sum(r['segment']==1 for r in ok)//2,
                extension900=sum(r['extension900'] for r in ok),
                extension900_both=sum(n==2 for n in Counter(r['site'] for r in ok if r['extension900']).values()),
                no_space=sum(r['space_ms']==0 for r in ok),
                any_occlusion=sum(r['front_blocked_ms']>0 for r in ok),
                intermittent=sum(r['front_first_ms']>r['front_ms'] for r in ok),
                max_ms={key:max(r[key] for r in ok) for key in metrics},
                at_least_ms={key:{str(t):sum(r[key]>=t for r in ok) for t in bands} for key in metrics},
                budget={str(t): Counter('space' if r['space_ms']<t else 'cone' if r['cone_ms']<t
                            else 'occlusion' if r['front_ms']<t else 'sufficient' for r in ok) for t in bands})


def build(dest):
    for p, expected in PINS.items():
        require(sha(p)==expected, 'input modified '+str(p))
    base = list(original())
    old = list(detours(design()))
    require(len(base)==448 and len({r['grid_cm'] for r in base})==224 and
            len({r['family'] for r in base})==99 and len(old)==16, 'coverage')
    require({r['site']:r['grid_cm'] for r in old}.items() <= {r['site']:r['grid_cm'] for r in base}.items(),
            'detour footprint')
    dest.mkdir(exist_ok=True)
    for name, rows in [('原路线',base),('避让',old)]:
        with (dest/(name+'.csv')).open('x', encoding='utf-8-sig',newline='') as fp:
            writer = csv.DictWriter(fp,fieldnames=dict.fromkeys(k for r in rows for k in r))
            writer.writeheader()
            writer.writerows(rows)
    report = dict(original=stats(base),detour=stats(old))
    for name, obj in [('汇总',report),('输入指纹',{str(p.relative_to(ROOT) if p==CAT else p):v for p,v in PINS.items()})]:
        with (dest/(name+'.json')).open('x') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2,sort_keys=True)
            f.write('\n')


if __name__=='__main__':
    build(Path(sys.argv[1]))
    from .sight_reach import compare
    compare(Path(sys.argv[1]))
