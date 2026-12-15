"""Re-score existing offline route evidence. Never imports a robot or a controller."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .envelope import _distance, _pose, static_clearance, sweep

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / 'unit_tests/task_p30w_s2r_refuge/fleet'
PASSAGE = ROOT / 'unit_tests/task_p30w_s2r_passage/main'
LINE = np.array([[2.6,2.,0.,1.,0.,0.,0.], [2.6,6.,0.,1.,0.,0.,0.]])
ZONE = (2.2,1.8,3.,6.2)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fits(scene):
    """Keep blocked hypothetical corridors in the table, flag as geometry only."""
    w, h = scene['size']
    line = static_clearance(LINE, scene, .14)
    zone = w >= 3 and h >= 6.2 and all(
        l >= 3. or r <= 2.2 or u >= 6.2 or t <= 1.8 for l,u,r,t,*_ in scene['boxes'])
    return dict(lane_axis_m=line['distance_m'], lane_disc=line['distance_m'] >= .14,
                lane_empty=zone, lane_valid=zone and line['distance_m'] >= .14)


def planar(scene, row):
    site = row['site']
    path = FLEET/'整批'/site/(site+'-nominal.json.gz')
    require(row['verified']=='True' and row['status']=='COMPLETED' and
            digest(path)==row['trace_sha256'], site+' SE2 source')
    with gzip.open(path) as z:
        rec = json.load(z)
    require(rec['columns'][:4]==['ms','x','y','yaw_rad'] and rec['result']['id']==site and
            len(rec['trace']) == int(row['samples']), site+' SE2 metadata')
    data = np.asarray([[0,*scene['start'],0.]]+[r[:4] for r in rec['trace']])
    t, x, y, a = data.T
    require(np.all(np.diff(t)==20) and rec['events'][-1]['ms']==t[-1], site+' SE2 clock')
    i = next(i for i, task in enumerate(rec['tasks']) if task[0]==3)
    start = next(e['ms'] for e in rec['events'] if e['index']==i)
    z = x*0.
    return (np.column_stack([x,y,z,np.cos(a/2),z,z,np.sin(a/2)]), start,
            dict(source=str(path.relative_to(ROOT)), sha256=row['trace_sha256']))


def mujoco(row):
    site = row['site']
    path = PASSAGE / row['source']
    fast = PASSAGE/'实验'/row['kind']/row['arm']/(site+'-body.npz')
    review = path.parent/'review.json'
    require(digest(path)==row['trace'] and
            digest(fast)==row['pose'], site+' MuJoCo source')
    with np.load(path) as z:
        obs = z['observations']
        p = np.vstack((z['warm'][-1,:7],z['plant'][:,:7]))
        require(list(z['columns'][:2])==['ms','step'] and len(obs)+1==len(p) and
                np.array_equal(obs[:,0],np.arange(len(obs))*20) and
                len(obs)*20==int(row['end_ms']), site+' MuJoCo clock')
    tasks = json.loads(review.read_text())['tasks']
    complete = row['strict']=='1' and row['clean']=='1'
    require(complete or row['kind']=='direct_clear', site+' incomplete detour')
    reached = int(obs[-1,1])+1
    require(len(tasks)==int(row['tasks']) and set(obs[:,1])==set(range(reached)) and
            (reached==len(tasks) if complete else reached<=len(tasks)),
            site+' MuJoCo task index')
    i = next(i for i, task in enumerate(tasks) if task[0]==3)
    start = int(obs[obs[:,1]==i,0][0]) if i<reached else None
    with np.load(fast) as z:
        q = z['q']
    require(q.shape==(28001,7) and np.array_equal(q[::40],p[:701]), site+' 0.5 ms prefix')
    prefix = sweep(q,dt_ms=.5)
    return p, start, dict(source=str(path.relative_to(ROOT)), sha256=row['trace'],
                          original_complete=complete, original_reason=row['reason'],
                          review_sha256=digest(review), prefix_sha256=row['pose'],
                          prefix_ms=json.dumps(prefix['windows_ms']), prefix_witness=prefix['witness_ms'])


def score(scene, branch, pose, return_ms, source):
    motion = static_clearance(pose,scene)
    center = _distance(pose[:,0],pose[:,1],(2.6,2.,2.6,6.))
    zone = _distance(pose[:,0],pose[:,1],ZONE)
    full = sweep(pose)
    start = sweep(pose[:1])
    end = sweep(pose[-1:])
    require(return_ms is None or (return_ms>0 and return_ms%20==0 and return_ms<20*(len(pose)-1)),
            'return clock')
    back = sweep(pose[return_ms//20:]) if return_ms is not None else None
    windows = full.pop('windows_ms')
    # At witness_ms, independently project the reported point back to the rounded box.
    heading, front, across = None, None, None
    if full['witness_ms'] is not None:
        t = full['witness_ms']/20
        k = min(int(t),len(pose)-2)
        x,y,a = _pose(pose[k:k+2])
        da = (a[1]-a[0]+np.pi)%(2*np.pi)-np.pi
        heading = a[0]+(t-k)*da
        d = np.array([2.6,full['witness_y']]) - ((1-t+k)*pose[k,:2]+(t-k)*pose[k+1,:2])
        c,s = np.cos(heading),np.sin(heading)
        front, across = np.round(np.array([[c,s],[-s,c]]) @ d,2)
        require(-.40<=front<=1.90 and abs(across)<=.84 and 2.<=full['witness_y']<=6.,
                scene['id']+' witness predicate')
    return dict(site=scene['id'], family=scene['family'], model=branch, **fits(scene),
                samples=len(pose), end_ms=(len(pose)-1)*20,
                edge_m=motion['edge_m'], fixed_box_m=motion['box_m'], nearest_m=motion['distance_m'],
                fixed_pass_586=motion['distance_m']>.586, planning_pass_800=motion['clear'],
                lane_center_m=float(center), lane_zone_m=float(zone),
                zone_pass_586=bool(zone>.586), zone_pass_800=bool(zone>.8),
                **full, witness_rad=heading, witness_fw=front, witness_lat=across,
                window_count=len(windows), windows_ms=json.dumps(windows),
                initial_witness=start['witness_ms'] is not None, initial_clear=start['clear'],
                return_start_ms=return_ms, return_clear=back and back['clear'],
                return_first_ms=return_ms+back['first_ms'] if back and not back['clear'] else None,
                return_witness=back and back['witness_ms'] is not None, return_margin_m=back and back['margin_m'],
                final_clear=end['clear'], **source)


def stats(rows):
    return dict(n=len(rows), valid_lane=sum(r['lane_valid'] for r in rows),
                axis_fits=sum(r['lane_disc'] for r in rows),
                certified_clear=sum(r['clear'] for r in rows),
                witnessed=sum(r['witness_ms'] is not None for r in rows),
                unresolved=sum(not r['clear'] and r['witness_ms'] is None for r in rows),
                opening_witness=sum(r['initial_witness'] for r in rows),
                return_recorded=sum(r['return_start_ms'] is not None for r in rows),
                return_witness=sum(bool(r['return_witness']) for r in rows),
                return_clear=sum(bool(r['return_clear']) for r in rows),
                final_clear=sum(r['final_clear'] for r in rows),
                min_fixed_m=min((r['nearest_m'] for r in rows),default=None),
                min_zone_m=min((r['lane_zone_m'] for r in rows),default=None),
                min_center_m=min((r['lane_center_m'] for r in rows),default=None),
                min_return_margin_m=min((r['return_margin_m'] for r in rows if r['return_start_ms'] is not None),default=None),
                **{k:sum(r[k] for r in rows) for k in
                   ('fixed_pass_586','planning_pass_800','zone_pass_586','zone_pass_800')})


def run(out):
    meta = FLEET/'整批/设计.json'
    listing = FLEET/'核验/明细.csv'
    cases = PASSAGE/'核验/任务.csv'
    maps = json.loads(meta.read_text())['maps']
    flat = [r for r in read(listing) if r['case']=='nominal']
    require(len(flat)==len(maps)==256 and set(r['site'] for r in flat)==set(maps), 'missing SE2')
    runs = [r for r in read(cases) if r['kind'] in ('avoid_clear','direct_clear')]
    require(len(runs)==48 and {(r['site'],r['kind']) for r in runs} ==
            {('R'+str(i),k) for k,n in [('avoid_clear',16),('direct_clear',32)]
             for i in range(501,501+n)}, 'missing MuJoCo')
    out.mkdir(exist_ok=True, parents=True)
    groups = {}
    for key in ('avoid_clear','direct_clear'):
        rows = [score(maps[r['site']],key,*mujoco(r)) for r in runs if r['kind']==key]
        groups[key] = stats(rows)
        write(out/(key+'.csv'),rows)
    rows = [score(maps[r['site']],'SE2',*planar(maps[r['site']],r)) for r in flat]
    groups['SE2'] = stats(rows)
    groups['SE2_valid_lane'] = stats([r for r in rows if r['lane_valid']])
    write(out/'planar.csv',rows)
    groups['source_sha256'] = {str(p.relative_to(ROOT)):digest(p) for p in [meta,listing,cases]}
    with (out/'report.json').open('x') as f:
        json.dump(groups,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print(json.dumps({k:(v['n'],v['witnessed']) for k,v in groups.items() if k!='source_sha256'}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
