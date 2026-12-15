"""Independent replay of pose packets and sparse reference corrections. No simulation calls."""
from pathlib import Path
import sys
import json
import math
from collections import Counter
import numpy as np

from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from s2r_rgb.catalog import distance
from .pose_check import aggregate, receipt, strict, export, yaw, wrap
from .pose_drift import PERIOD, SPAN, MODES, BIAS, LAG


def planar(q):
    return np.column_stack((q[:,:2],yaw(q)))


def normalize(raw,start,refs):
    x = planar(raw)
    offsets = np.zeros_like(x)
    offsets[0] = [*start,0.]-x[0]
    last = np.zeros(len(x),dtype=int)
    for tick, ref in refs.items():
        last[tick] = tick
        offsets[tick] = ref-x[tick]
    return x + offsets[np.maximum.accumulate(last)]


def compare(actual, expected):
    np.testing.assert_allclose(actual[:,:2],expected[:,:2],atol=1e-10,rtol=0)
    np.testing.assert_allclose(wrap(actual[:,2]-expected[:,2]),0.,atol=1e-10)


def evaluate(root, scene, row, prior):
    mode, key = row['mode'],row['id']
    folder = root/mode
    for suffix, attr in [('.npz','trajectory'),('.json','decision')]:
        require(sha(folder/(key+suffix))==row[attr],'record hashes')
    doc = json.loads((folder/f'{key}.json').read_text())
    r,tasks,events = doc['result'],doc['tasks'],doc['events']
    with np.load(folder/f'{key}.npz') as f:
        p,w,raw,est,request = [f[k] for k in ('plant','warm_pose','raw','estimate','requested')]
        n = len(p)
        require(p.shape==(n,45) and f['mit'].shape==(n,16,6) and len(set(f['axis']))==16,'plant')
        require(w.shape==(80,7) and est.shape==raw.shape==(n+1,7),'packet count')
        require(all(np.isfinite(f[k]).all() for k in f.files if k!='axis'),'nonfinite')
        with np.load(prior/'基线与扰动/zero'/f'{key}.npz') as archive:
            np.testing.assert_array_equal(w,archive['warm_pose'])
        if mode.startswith('sparse'):
            baseline = root/mode.replace('sparse','dock')/f'{key}.npz'
            with np.load(baseline) as other:
                for k in ('plant','raw','estimate','mit','command','requested'):
                    np.testing.assert_array_equal(f[k][:PERIOD],other[k][:PERIOD])
    hist = planar(np.vstack((w,p[:,:7])))
    truth = hist[79:]
    delayed = hist[79-LAG:79-LAG+n+1]
    sign = 1 if mode.endswith('plus') else -1
    bias = np.array([*BIAS[:2],math.radians(BIAS[2])])
    compare(planar(raw),delayed+sign*(1.+np.arange(n+1)[:,None]/SPAN)*bias)
    refs = {int(k):v for k,v in row['references'].items()}
    expected = list(range(PERIOD,n+1,PERIOD)) if mode.startswith('sparse') else []
    require(sorted(refs)==expected,'reference clock')
    for tick, ref in refs.items():
        require(abs(math.dist(ref[:2],delayed[tick,:2])-.010)<1e-9,'reference accuracy')
        require(abs(math.degrees(wrap(ref[2]-delayed[tick,2])))<=.35+1e-9,'reference angle')
    compare(planar(est),normalize(raw,scene['start'],refs))
    idx = np.repeat([v['index'] for v in events],10)[:n]
    xy = truth[:-1,:2]
    targets = np.array([scene['start']]+[t[1] for t in tasks])
    dev = distance(xy,targets[idx],targets[idx+1])
    gaps = np.minimum(xy,scene['size']-xy).min(axis=1)
    for a,b,c,d,_ in scene['boxes']:
        delta = np.maximum(np.maximum([a,b]-xy,xy-[c,d]),0.)
        gaps = np.minimum(gaps,np.linalg.norm(delta,axis=1))
    hits = np.flatnonzero((dev>.12)|(gaps<.67))
    require(r['trip_ms']==(20*int(hits[0]) if len(hits) else None),'truth guard')
    reason = r['reason']
    if len(hits):
        reason = 'path' if dev[hits[0]]>.12 else 'clearance'
        require(not request[hits[0]:].any(),'trip ignored')
    for v in events:
        k = v['ms']//20
        if not v['permit'] or v['truth']:
            require(not v['permit'] and not request[k:k+10].any(),'motion denied')
        goal,h = tasks[v['requested']][1:3]
        require(abs(v['em']-math.dist(goal,est[k,:2]))<1e-9,'estimated position')
        require(abs(v['ed']-abs(math.degrees(wrap(h-yaw(est[k])))))<1e-9,'estimated angle')
    replies = [receipt(v,tasks,p,est) for v in doc['feedback']]
    require(len(replies)==r['receipts'] and sum(v['accepted'] for v in replies)==r['accepted'],'count')
    require([x['index'] for x in replies]==list(range(len(replies))),'order')
    status = [v['status'] for v in replies]
    cnt = Counter(status)
    passed = strict(r['estimated_pass'] and r['complete'] and r['collision'] is None and not len(hits)
                    and r['min_person_gap_m']>0 and r['stop_ms']<=2200 and r['resume_after_clear_ms']>=2000
                    and r['wheels']==4 and not r['contact_issue'],status,len(tasks))
    if r['estimated_pass'] and not passed:
        reason='false_accept'
    first = next((v['ms'] for v in replies if v['status']=='false_accept'),None)
    err = planar(est)-truth
    summary = dict(case=mode,layout=key,sim_s=r['sim_s'],actions=r['actions'],receipts=len(replies),
        accepted=r['accepted'],valid=cnt['valid'],false_accept=cnt['false_accept'],
        false_reject=cnt['false_reject'],rejected=cnt['rejected'],checks=r['checks'],
        estimated_pass=int(r['estimated_pass']),truth_pass=int(passed),first_false_ms=first,
        reason=reason,trip_ms=r['trip_ms'],collision=r['collision'],peak_dev_mm=1000*float(dev.max()),
        max_accepted_mm=max((v['true_mm'] for v in replies if v['accepted']),default=None),
        max_accepted_deg=max((v['true_deg'] for v in replies if v['accepted']),default=None),
        peak_observation_mm=1000*float(np.linalg.norm(err[:,:2],axis=1).max()),
        peak_observation_deg=float(np.abs(np.degrees(wrap(err[:,2]))).max()),
        min_clearance_m=float(gaps.min()),person_gap_m=r['min_person_gap_m'],stop_ms=r['stop_ms'],
        resume_ms=r['resume_after_clear_ms'],refs=len(refs),end_drift_mm=50*n/SPAN,
        end_drift_deg=2*n/SPAN,trajectory=f'{mode}/{key}.npz',sha256=row['trajectory'])
    return summary, [dict(case=mode,layout=key,**v) for v in replies]


def run(root,dest):
    plan = json.loads((root/'plan.json').read_text())
    for name,digest in plan['code'].items():
        require(sha(Path(__file__).with_name(name))==digest,'code drift')
    items = json.loads((root/'runs.json').read_text())
    scenes = {s['id']:s for s in unseen()}
    require([(r['mode'],r['id']) for r in items]==[(m,k) for m in MODES for k in scenes],'trials')
    laps, replies = [], []
    for row in items:
        lap,detail = evaluate(root, scenes[row['id']], row, Path(plan['prior']))
        laps.append(lap)
        replies.extend(detail)
    stats = aggregate(laps,replies)
    dest.mkdir()
    export(dest/'逐圈.csv',laps)
    export(dest/'逐回执.csv',replies)
    write(dest/'汇总.json',stats)
    for mode,item in stats.items():
        print(mode,item)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
