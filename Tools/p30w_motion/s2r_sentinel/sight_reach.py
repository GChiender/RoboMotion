"""Counterfactual stationary range envelope, independent of the simulated policy."""
from math import cos, sin
import numpy as np
from patrol30 import route
from .sight_field import EDGE, time_windows, visible


def screening(scene, c):
    """Stationary at segment start, aligned with segment heading."""
    x,y = scene['start']
    h = c['anchor'][2]
    dx,dy = cos(h), sin(h)
    sign = -c['side']
    base = .72+sign*c['line_offset']

    def point(d):
        return x+1.4*dx-sign*d*dy, y+1.4*dy+sign*d*dx

    lo, hi = 0,101
    while lo+1 < hi:
        mid = (lo+hi)//2
        if route.clear(scene,point(base),point(base+.02*mid),.14):
            lo = mid
        else:
            hi = mid
    lead = 20*lo
    duration = max(0, round(lead+1000*(base-EDGE)))
    lateral = EDGE+(np.arange(duration)+.5)/1000
    a,b = point(lateral)
    seen = visible(scene,x,y,a,b)
    within = np.hypot(1.4,lateral)<=3.4
    wide = seen & within
    screen = wide & (lateral<=1.32)
    return dict(lead_cap_ms=lead,available_ms=duration,
                wide_first_ms=time_windows(wide)[0],wide_ms=time_windows(wide)[1],
                screen_ms=time_windows(screen)[1],wide_margin_ms=max(0,time_windows(wide)[1]-100))


def compare(dest):
    import csv
    import json
    from .sight_maps import DATA, CAT, design, require
    from .sight_field import flank

    cfg = design()
    source = {}
    with CAT.open(encoding='utf-8-sig') as f:
        for item in csv.DictReader(f):
            path = DATA/item['source']
            if path not in source:
                raw = json.loads(path.read_text())
                source[path] = raw.get('sites',raw)
    maps = {s:g for data in source.values() for s,g in data.items()}
    result = []
    totals = {}
    cases = ('原路线','避让')
    for case in cases:
        rows = []
        with (dest/(case+'.csv')).open(encoding='utf-8-sig') as fp:
            for row in csv.DictReader(fp):
                site = row['site']
                record = dict(case=case,site=site,from_side=row['from_side'],status=row['status'])
                result.append(record)
                if row['status']!='ok':
                    continue
                p,q = ([float(row[k+'_x']),float(row[k+'_y'])] for k in ('start','end'))
                scene = dict(maps[site], start=p)
                c = flank(scene,[q],{},int(row['side']))
                if case=='避让':
                    require(c['anchor']==cfg['conditions'][row['condition']][site]['anchor'],'detour')
                record.update(screening(scene,c))
                require((record['lead_cap_ms']>=900)==bool(int(row['extension900'])),'900 cap')
                rows.append(record)
        totals[case] = dict(
            evaluated=len(rows),cap_2000=sum(r['lead_cap_ms']==2000 for r in rows),
            interruptions=sum(r['wide_first_ms']>r['wide_ms'] for r in rows),
            at_least_ms={str(t):{key:sum(r[key]>=t for r in rows) for key in
                       ('available_ms','wide_ms','screen_ms','wide_margin_ms')}
                       for t in (500,1160,1400)},
            peak_ms={key:max(r[key] for r in rows) for key in ('wide_ms','screen_ms','wide_margin_ms')})
    with (dest/'候位.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        writer = csv.DictWriter(fp,fieldnames=dict.fromkeys(k for r in result for k in r))
        writer.writeheader()
        writer.writerows(result)
    with (dest/'候位.json').open('x') as f:
        json.dump(totals,f,ensure_ascii=False,indent=2,sort_keys=True)
        f.write('\n')
