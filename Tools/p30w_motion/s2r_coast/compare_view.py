"""Three aligned closed-loop arrival comparisons. Read only archived map, CSV, NPZ and review."""
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

BRANCHES = [('新图','核验/straight'),('新图','核验/pulse'),('提前','早核/new')]
SITES = tuple('T'+str(i) for i in range(701,733))


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def coast(active,angles,first,stop):
    """One final zero-command interval. First angle is the state before its first tick."""
    require(0<=first<stop<=len(active) and len(angles)==len(active)+1 and
            np.isfinite(angles[first:stop+1]).all(), 'bad step interval')
    nz = np.flatnonzero(active[first:stop])
    if not len(nz) or active[stop-1]:
        return None
    start = first+int(nz[-1])+1
    change = np.rad2deg(np.unwrap(angles[start:stop+1])-angles[start])
    peak = int(np.argmax(np.abs(change)))
    return dict(start=20*start, peak=round(float(abs(change[peak])),4),
                peak_ms=20*peak, end=round(float(change[-1]),4), deg=np.round(change,4).tolist())


def connected_stop(active,yaw,stage,a,b):
    """Continue an existing zero interval across dispatch boundaries until motion resumes."""
    if active[b-1]:
        return None
    previous = np.flatnonzero(active[:b])
    if not len(previous):
        return None
    z = int(previous[-1])+1
    later = np.flatnonzero(active[b:])
    end = int(b+later[0]) if len(later) else len(active)
    result = coast(active,yaw,z-1,end)
    result.update(origin=int(stage[z-1]),inherited=bool(z<a),until=20*end,
                  step_end_ms=20*(b-z))
    return result


def error(a,b):
    return math.degrees(math.remainder(a-b,2*math.pi))


def inventory(src,folder):
    with (src/folder/'任务.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    by = {v['site']:v for v in rows}
    require(len(rows)==32 and set(by)==set(SITES) and
            all(r['kind']=='avoid_clear' and r['target']=='0' for r in rows),folder+' incomplete')
    return by


def record(path,site):
    raw = path.read_bytes()
    review = path.with_name('review.json').read_bytes()
    doc = json.loads(review)
    require(doc['layout']==site and doc['tasks'][-1][1]==[1.8,5.6] and
            abs(doc['tasks'][-1][2])<1.e-8,'layout')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        p = np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
        cmd = z['command']
        obs = z['observations']
        require(list(z['columns'][:2])==['ms','step'],'schema')
    n = len(cmd)
    require(len(p)==n+1 and len(obs)==n and np.array_equal(obs[:,0],np.arange(n)*20)
            and np.isfinite(cmd).all() and np.isfinite(p).all() and
            doc['events'][-1]['ms']==20*n,'clock')
    w,x,y,z = p[:,3:7].T
    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    active = np.any(abs(cmd)>1.e-10,axis=1)
    stage = obs[:,1]
    starts = np.flatnonzero(np.diff(np.r_[-1,stage]))
    require(np.array_equal(stage[starts],np.arange(len(starts))) and
            len(starts)<=len(doc['tasks']), 'task sequence')
    replies = doc['replies']
    require([r['index'] for r in replies]==list(range(len(replies))) and
            len(replies)<=len(starts),'receipt order')
    geometry = {g['ms']:g for g in doc['geometry']}
    steps = []
    keep = set(range(0,n,20)) | {n}
    review_ms = next((e['ms'] for e in doc['events'] if e['status']=='REVIEW'),None)
    for j,(a,b) in enumerate(zip(starts,np.r_[starts[1:],n])):
        a,b = int(a),int(b)
        k,target,goal,inspect = doc['tasks'][j]
        keep.update((a,b))
        accepted = j<len(replies) and replies[j]['accepted']
        if accepted:
            require(replies[j]['ms']==b*20,'arrival timestamp')
        check_at = b*20 if accepted else review_ms
        check = geometry.get(check_at)
        if check is not None:
            require(check['goal'][:2]==target and abs(check['goal'][2]-goal)<1.e-8,'geometry association')
            measurement = check['result']
            geo = dict(ms=check_at,accepted=measurement['allow'],why=measurement['reason'],
                       deg=measurement.get('error_deg'),mm=1000*measurement['error_m']
                       if measurement.get('error_m') is not None else None)
        else:
            require(not accepted,'missing geometry')
            geo = None
        turn = connected_stop(active,yaw,stage,a,b)
        if turn is not None:
            zero = turn['start']//20
            turn['initial'] = round(error(yaw[zero],doc['tasks'][turn['origin']][2]),4)
            turn['stopAt'] = [round(float(v),4) for v in p[zero,:2]]
            keep.add(zero)
        step = dict(first=a*20,stop=b*20,coast=turn,goal=goal,accepted=accepted,geometry=geo,
                    error_deg=round(error(yaw[b],goal),4),error_mm=round(1000*math.dist(p[b,:2],target),3),
                    at=[round(float(v),4) for v in p[b,:2]],yaw=round(float(yaw[b]),6))
        steps.append(step)
    require(len(geometry)==sum(s['geometry'] is not None for s in steps),'missing geometry event')
    # 0.4 s display chords, with every task boundary and final zero tick preserved.
    selected = sorted(keep)
    values = np.column_stack([selected,np.rint(p[selected,:2]*1000)]).astype(int).tolist()
    return dict(sha=sha256(raw).hexdigest(),review=sha256(review).hexdigest(),tasks=doc['tasks'],
                start=p[0].tolist(),reason=doc['reason'],end_ms=n*20,review_ms=review_ms,steps=steps,
                path=values,home_mm=float(1000*np.linalg.norm(p[-1,:2]-[1.8,5.6])),
                heading_deg=float(np.rad2deg(yaw[-1])),length_m=float(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).sum()))


def verify(rec,row):
    require(rec['sha']==row['trace'] and rec['reason']==row['reason'] and rec['end_ms']==int(row['end_ms'])
            and rec['review_ms']==(int(row['review_ms']) if row['review_ms'] else None), 'trace identity')
    for k in ('home_mm','heading_deg','length_m'):
        require(abs(rec[k]-float(row[k]))<1.e-7,k+' mismatch')
    require(len(rec['tasks'])==int(row['tasks']) and
            sum(s['accepted'] for s in rec['steps'])==int(row['steps']), 'step count')
    rec.update({k:int(row[k]) for k in ('chosen','signed','strict','docked','swept')})
    rec.update(fixed_m=float(row['fixed_m']),provider=row['provider'])


def collect(root):
    src = Path(root).resolve(strict=True)
    scenes = json.loads((src/'地图/地图.json').read_text())
    require(set(scenes)==set(SITES),'missing site')
    sets = [(folder,inventory(src,table)) for folder,table in BRANCHES]
    out = []
    for site in SITES:
        m = scenes[site]
        require(m['id']==site and m['start']==[1.8,5.6],'map identity')
        variants = []
        for folder,table in sets:
            r = table[site]
            path = src/folder/r['source']
            require(path.resolve().is_relative_to(src/folder) and path.name=='trace.npz','trace path')
            rec = record(path,site)
            verify(rec,r)
            variants.append(rec)
        tasks = [r.pop('tasks') for r in variants]
        require(tasks[0]==tasks[1]==tasks[2] and len({tuple(r['start']) for r in variants})==1 and
                len({r['provider'] for r in variants})==1,'different plan or start')
        out.append(dict(**m,tasks=tasks[0],cases=variants))
    return out


def render(root):
    data = json.dumps(collect(root),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('compare_view.html').read_text()
    require(template.count('__COMPARISONS__')==1,'template')
    return template.replace('__COMPARISONS__',data.replace('<',r'\u003c'))


if __name__=='__main__':
    html=render(sys.argv[1])
    with Path(sys.argv[2]).open('x',encoding='utf-8') as f:
        f.write(html)
    print(len(html.encode()),sha256(html.encode()).hexdigest())
