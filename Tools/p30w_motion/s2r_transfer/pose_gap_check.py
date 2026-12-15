"""Verify matched runs and selectively withhold stale feedback on the stored timeline."""
from pathlib import Path
import sys
import json
import math
from collections import Counter
import random
import numpy as np

from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from s2r_rgb.catalog import distance
from .pose_check import aggregate, receipt, strict, export, yaw, wrap
from .pose_drift import PERIOD, SPAN, BIAS, LAG
from .pose_drift_check import planar, normalize, compare, evaluate as original
from .pose_gap import SCHEDULES, MODES


def elapsed(times,t):
    return t-max([0]+[stamp for stamp in times if stamp<=t])


def schedule_mask(schedule, ticks):
    due = list(range(3000,ticks+1,3000))
    if schedule=='single':
        return [k for k in due if k!=9000]
    if schedule=='every2':
        return list(range(6000,ticks+1,6000))
    if schedule=='long':
        return [k for k in due if not 6000<=k<=12000]
    raise ValueError('unknown policy')


# Preserve the frozen per-tick pose, guard and receipt checks from pose_drift_check.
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
        baseline = prior/mode/f'{key}.npz'
        before = min(row['lost_ticks'])
        with np.load(baseline) as other:
            np.testing.assert_array_equal(w,other['warm_pose'])
            for k in ('plant','raw','estimate','mit','command','requested'):
                np.testing.assert_array_equal(f[k][:before],other[k][:before])
    hist = planar(np.vstack((w,p[:,:7])))
    truth = hist[79:]
    delayed = hist[79-LAG:79-LAG+n+1]
    sign = 1 if mode.endswith('plus') else -1
    bias = np.array([*BIAS[:2],math.radians(BIAS[2])])
    compare(planar(raw),delayed+sign*(1.+np.arange(n+1)[:,None]/SPAN)*bias)
    refs = {int(k):v for k,v in row['references'].items()}
    expected = schedule_mask(row['schedule'],n)
    due = list(range(PERIOD,n+1,PERIOD))
    require(sorted(refs)==expected and sorted(row['lost_ticks'])==sorted(set(due)-set(expected)),'clock')
    rng = random.Random(row['seed'])
    require(row['seed']==20261212+int(key[1:]),'noise seed')
    for tick in due:
        angle = rng.uniform(-math.pi,math.pi)
        err = [.01*math.cos(angle),.01*math.sin(angle),math.radians(rng.uniform(-.35,.35))]
        if tick in refs:
            target = delayed[tick]+err
            np.testing.assert_allclose(refs[tick][:2],target[:2],rtol=0,atol=1e-10)
            require(abs(wrap(refs[tick][2]-target[2]))<=1e-10,'reference angle')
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
    spec = json.loads((root/'plan.json').read_text())
    prior = Path(spec['previous'])
    require(sha(prior/'runs.json')==spec['previous_runs'],'changed baseline')
    for name,digest in spec['code'].items():
        require(sha(Path(__file__).with_name(name))==digest,'changed code')
    scenes = {s['id']:s for s in unseen()}
    pair = [(m,k) for m in MODES for k in scenes]
    before = [dict(row,schedule='regular',lost_ticks=[]) for row in
              json.loads((prior/'runs.json').read_text()) if row['mode'] in MODES]
    now = json.loads((root/'runs.json').read_text())
    require([(r['mode'],r['id']) for r in before]==pair, 'baseline jobs')
    require([(r['schedule'], r['mode'],r['id']) for r in now]==
            [(s,m,k) for s in SCHEDULES for m,k in pair], 'test jobs')
    laps, replies = [], []
    for entry in before+now:
        sched = entry['schedule']
        scene = scenes[entry['id']]
        if sched=='regular':
            lap, details = original(prior,scene,entry,Path(spec['prior']))
            lap['trajectory'] = str(prior/lap['trajectory'])
        else:
            lap, details = evaluate(root/sched,scene,entry,prior)
            lap['trajectory'] = sched+'/'+lap['trajectory']
        deliveries = sorted(int(i)*20 for i in entry['references'])
        for item in details:
            gap = elapsed(deliveries,item['ms'])
            item.update(case=sched,direction=entry['mode'].split('_')[1],
                        elapsed_since_delivery_ms=gap,withhold=int(item['accepted'] and gap>=60000))
        held = [x for x in details if x['withhold']]
        lap.update(case=sched,direction=entry['mode'].split('_')[1],
                   lost=len(entry['lost_ticks']),complete=int(lap['accepted']==lap['actions']),
                   withheld_false=sum(x['status']=='false_accept' for x in held),
                   withheld_valid=sum(x['status']=='valid' for x in held),
                   first_withheld_ms=min((x['ms'] for x in held),default=None))
        laps.append(lap)
        replies.extend(details)
    stats=aggregate(laps,replies)
    for case,stats_row in stats.items():
        selected = [r for r in laps if r['case']==case]
        stats_row.update({k:sum(row[k] for row in selected) for k in
                         ('complete','refs','lost','withheld_false','withheld_valid')})
        stats_row['remaining_false'] = stats_row['false_accept']-stats_row['withheld_false']
        stats_row['laps_with_holds'] = sum(r['first_withheld_ms'] is not None for r in selected)
        print(case,stats_row)
    dest.mkdir()
    export(dest/'逐圈.csv',laps)
    export(dest/'逐回执.csv',replies)
    export(dest/'误报及暂缓.csv',[r for r in replies if r['status']!='valid' or r['withhold']])
    write(dest/'汇总.json',stats)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
