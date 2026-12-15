"""Self-contained offline playback of the eight recorded MuJoCo trials per layout."""
import base64
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

CASES = ('avoid_clear','avoid_plusslow','avoid_minusslow','avoid_plusfast',
         'avoid_minusfast','avoid_right','avoid_left')
SITES = tuple('S'+str(i) for i in range(601,633))
UNITS = ('standard','buffer')
DETAILS = ('chosen usable strict swept docked signed end_ms heading_deg home_mm length_m fixed_m '
           'first_sweep sweep_ms witness_ms witness_y margin_m expected_ms entry_ms overlap_ms '
           'high_ms occupied_ms stable_ms zero_ms deny_ms review_ms alarm_ms gap_mm all_still '
           'closest_ms speed side intersect episodes holds peak_tilt').split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate_keys(rows, plan):
    kinds = CASES if plan=='buffer' else CASES[:1]
    expected = {(s,k,plan) for s in SITES for k in kinds}
    keys = {(r['site'],r['kind'],r['plan']) for r in rows}
    require(plan in UNITS and len(rows)==len(keys) and keys==expected,'missing or duplicate trial')
    return {(r['site'],r['kind']):r for r in rows}


def return_start(steps, times):
    """Return begins with the first new task after the third inspection."""
    require(len(times)<=3 and all(0<=t<len(steps)*20 and t%20==0 for t in times)
            and all(a<b for a,b in zip(times,times[1:])), 'inspection clock')
    if len(times)<3:
        return None
    last = times[-1]//20
    candidates = np.flatnonzero(steps>steps[last])
    return int(candidates[0])*20 if len(candidates) else None


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def events(path, expected):
    by = defaultdict(list)
    for r in rows(path):
        key = r['site'],r['kind']
        require(key in expected and r['arm']==expected[key]['arm'],'foreign timestamp')
        by[key].append(r)
    return by


def value(v):
    if v=='':
        return None
    x = float(v)
    require(math.isfinite(x), 'non-finite result')
    return int(x) if x.is_integer() else x


def encode(matrix):
    """Pack exact ticks and integer metric units in explicitly little-endian words."""
    require(np.isfinite(matrix).all() and np.all(matrix>=0) and np.all(matrix<=65535),
            'packed range')
    return base64.b64encode(matrix.astype('<u2').tobytes()).decode('ascii')


def sample_indices(n, stamps):
    # Preserve the 20 ms critical prefix, last 2 s, task switches, and event neighbours.
    keep = np.zeros(n,dtype=bool)
    keep[::10] = True
    keep[:701] = True
    keep[-101:] = True
    for at in stamps:
        if at is not None:
            require(0<=at<=(n-1)*20, 'event out of range')
            k = int(at//20)
            keep[max(k-1,0):k+3] = True
    return np.flatnonzero(keep)


def check_ticks(ticks, pose, yaw, obs, data):
    """Validate the target series against the plant and both authorizations."""
    n = len(ticks)
    require(n==700 and n<len(pose) and all(int(r['t'])==i*20 for i,r in enumerate(ticks)),
            'incomplete 14s series')
    def col(k):
        return np.fromiter((float(r[k]) for r in ticks),dtype=float)
    require(np.array_equal(col('x'),pose[:n,0]) and np.array_equal(col('y'),pose[:n,1]) and
            np.allclose(col('heading'),yaw[:n],rtol=0.,atol=1.e-11), 'plant clock mismatch')
    enabled = col('enabled')
    graph = col('graph')
    inside = col('inside_ms')
    lower = col('overlap_ms')
    upper = col('graph_overlap_ms')
    require(np.array_equal(enabled,obs[:n,17]) and np.all(enabled<=graph) and
            np.all((inside>=0)&(inside<=20)) and
            np.array_equal(inside*enabled,lower) and np.array_equal(inside*graph,upper) and
            inside.sum()==data['occupied_ms'] and lower.sum()==data['overlap_ms'] and
            upper.sum()==data['high_ms'],'overlap mismatch')
    def first(array):
        ix = np.flatnonzero(array)
        return int(ix[0])*20 if len(ix) else None
    data['first_exec'] = first(lower)
    data['first_graph'] = first(upper)
    require(first(inside)==(None if data['entry_ms'] is None else data['entry_ms']//20*20),
            'entry clock')
    actor = np.zeros((n,3),dtype=float)
    for i,r in enumerate(ticks):
        require(bool(r['person_x'])==bool(r['person_y']),'partial person')
        if r['person_x']:
            actor[i,:2] = np.rint([1000.*float(r[k]) for k in ('person_x','person_y')])
            actor[i,2] = 1
    require(bool(actor[:,2].any())==(data['expected_ms'] is not None),'target presence')
    actor[:,2] += 2*(inside>0)+4*enabled+8*graph+16*col('stopped')+32*col('blocked')
    data['prefix'] = encode(actor)


def trial(src, row, ticks, visits):
    path = src/row['source']
    require(path.resolve().is_relative_to(src) and path.name=='trace.npz' and
            row['source'].startswith(('原带/' if row['plan']=='standard' else '宽带/')+row['kind']+'/'),
            'trace scope')
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==row['trace'], 'trace digest')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        p = np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
        obs = z['observations']
        require(list(z['columns'][:2])==['ms','step'] and z['columns'][17]=='permitted','trace schema')
    require(len(p)==len(obs)+1 and np.isfinite(p).all() and np.isfinite(obs[:,[0,1,17]]).all()
            and np.array_equal(obs[:,0],np.arange(len(obs))*20)
            and np.isin(np.diff(obs[:,1]),[0,1]).all(), 'plant steps')
    w,x,y,z = p[:,3:7].T
    yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    dist = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
    d = {k:value(row[k]) for k in DETAILS}
    d.update({k:row[k] for k in ('kind','plan','site','reason','result','provider','trace','phase')})
    require(len(obs)*20==d['end_ms'] and abs(d['length_m']-dist[-1])<1.e-7 and
            abs(d['heading_deg']-np.rad2deg(yaw[-1]))<1.e-7 and
            abs(1000*np.linalg.norm(p[-1,:2]-[1.8,5.6])-d['home_mm'])<1.e-6,'end mismatch')
    require([int(r['station']) for r in visits]==list(range(1,len(visits)+1)) and
            sum(int(r['signed']) for r in visits)==d['signed'],'visit mismatch')
    d['visits'] = [[int(r['t']),int(r['signed'])] for r in visits]
    marks = [r[0] for r in d['visits']]
    d['return_ms'] = return_start(obs[:,1],marks)
    if d['strict']:
        require(d['return_ms'] is not None and d['signed']==3, 'complete without home leg')
    check_ticks(ticks,p,yaw,obs,d)
    times = [d[key] for key in ('expected_ms','entry_ms','first_sweep','witness_ms','return_ms',
                                 'review_ms','alarm_ms','deny_ms','zero_ms','stable_ms','closest_ms')]
    i = sample_indices(len(p),marks+times)
    # Five uint16 fields: clock in 20 ms ticks, XY mm, heading mrad+4000, length mm.
    d['trajectory'] = encode(np.column_stack([i,np.rint(1000*p[i,:2]),
                                              4000+np.rint(1000*yaw[i]),np.rint(1000*dist[i])]))
    return d


def series(src,plan):
    folder = src/('原带核验' if plan=='standard' else '宽带核验')
    jobs = validate_keys(list(rows(folder/'任务.csv')),plan)
    visits = events(folder/'点检.csv',jobs)
    # Input timing rows are in trial blocks. Bound memory by holding one block at a time.
    from itertools import groupby
    seen = set()
    for key, block in groupby(rows(folder/'时序.csv'), key=lambda r:(r['site'],r['kind'])):
        require(key in jobs and key not in seen, 'invalid timing series')
        seen.add(key)
        ticks = list(block)
        require(all(v['arm']==jobs[key]['arm'] for v in ticks), 'wrong arm')
        yield trial(src,jobs[key],ticks,visits[key])
    require(seen==set(jobs),'missing timing series')


def collect(src):
    src = Path(src).resolve(strict=True)
    maps = json.loads((src/'地图/地图.json').read_text())
    require(set(maps)==set(SITES) and all(maps[s]['id']==s and maps[s]['start']==[1.8,5.6]
            and maps[s]['size']==[14.,11.2] for s in maps),'layout scope')
    trials = {(r['site'],r['plan'],r['kind']):r for mode in UNITS for r in series(src,mode)}
    require(len(trials)==256,'trial count')
    for s,scene in maps.items():
        scene['trials'] = [trials[s,'standard',CASES[0]],*(trials[s,'buffer',k] for k in CASES)]
    return [maps[s] for s in SITES]


def render(src):
    """Create the identical UTF-8 document from a sealed copy at any location."""
    data = json.dumps(collect(src),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('tracks.html').read_text()
    require(template.count('__RECORDS__')==1, 'template')
    return template.replace('__RECORDS__',data.replace('<',r'\u003c'))


if __name__=='__main__':
    html = render(sys.argv[1])
    with Path(sys.argv[2]).open('x',encoding='utf-8') as out:
        out.write(html)
    print(len(html.encode()),hashlib.sha256(html.encode()).hexdigest())
