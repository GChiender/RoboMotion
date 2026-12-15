"""Independent scoring from immutable simulation records. A false acceptance invalidates a lap."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from s2r_rgb.audit import errors
from s2r_rgb.catalog import distance
from s2r_rgb.inputs import require, sha, write
from s2r_rgb.unseen import unseen
from .pose import BIAS, CASES, adjudicate


def yaw(q):
    w,x,y,z = q[...,3:7].T
    return np.arctan2(2*(w*z+x*y), w*w+x*x-y*y-z*z)


def wrap(rad):
    return (rad+np.pi)%(2*np.pi)-np.pi


def receipt(r, tasks, plant, estimate):
    at = r['ms']//20
    i = r['index']
    leg, goal, h, inspection = tasks[i]
    true = errors(plant, r['ms'], goal, h)
    em = math.dist(estimate[at,:2],goal)
    ed = abs(math.degrees(wrap(h-yaw(estimate[at]))))
    np.testing.assert_allclose([em, ed, *true[2:]],
                             [r[k] for k in ('pos','ang','velocity','omega')], atol=1e-9, rtol=0)
    require(adjudicate(r['accepted'], [em,ed,*true[2:]]) in ('valid','rejected'),
            'estimated acceptance inconsistency')
    return dict(index=i, leg=leg, inspect=inspection, ms=r['ms'], accepted=int(r['accepted']),
                status=adjudicate(r['accepted'],true), est_mm=1000*em, est_deg=ed,
                true_mm=1000*true[0], true_deg=true[1], velocity=true[2], omega=true[3])


def inspect(scene, folder, mode, dock):
    key = scene['id']
    data = json.loads((folder/f'{key}.json').read_text())
    r, events, tasks = data['result'], data['events'], data['tasks']
    with np.load(folder/f'{key}.npz') as f:
        state, warm, raw, pose = [f[k] for k in ('plant','warm_pose','raw','estimate')]
        n = len(state)
        require(state.shape==(n,45) and warm.shape==(80,7) and raw.shape==pose.shape==(n+1,7),'poses')
        require(f['mit'].shape==(n,16,6) and len(set(f['axis']))==16,'actuator log')
        require(all(np.all(np.isfinite(f[k])) for k in f.files if k!='axis'),'non-finite observations')
        requested = f['requested']
        require(requested.shape==(n,3) and f['command'].shape==(n,3),'commands')
    # Independent derivation of timestamps, planar errors and heading. No assumption about the sign of q.
    lag, sign = CASES[mode]
    history = np.vstack((warm, state[:,:7]))
    actual = history[79:]
    delayed = history[79-lag:79-lag+n+1]
    np.testing.assert_allclose(raw[:,:2], delayed[:,:2]+sign*np.array(BIAS[:2]), atol=1e-11, rtol=0)
    np.testing.assert_allclose(wrap(yaw(raw)-yaw(delayed)-math.radians(sign*BIAS[2])),0.,atol=1e-11)
    if dock:
        np.testing.assert_allclose(pose[:,:2],raw[:,:2]-raw[0,:2]+scene['start'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(wrap(yaw(pose)-yaw(raw)+yaw(raw[0])),0.,atol=1e-10)
    else:
        np.testing.assert_array_equal(pose,raw)
    require([e['ms'] for e in events]==list(range(0,n*20+1,200)),'timing')
    targets = np.array([scene['start']]+[t[1] for t in tasks])
    idx = np.repeat([e['index'] for e in events],10)[:n]
    pos = actual[:-1,:2]
    dev = distance(pos,targets[idx],targets[idx+1])
    width,height = scene['size']
    gaps = np.minimum(pos,[width,height]-pos).min(axis=1)
    for a,b,c,d,_ in scene['boxes']:
        dz = np.maximum(np.maximum([a,b]-pos,pos-[c,d]),0.)
        gaps = np.minimum(gaps,np.linalg.norm(dz,axis=1))
    hits = np.flatnonzero((dev>.12)|(gaps<.67))
    require(r['trip_ms']==(20*int(hits[0]) if len(hits) else None),'truth guard mismatch')
    cause = ''
    if len(hits):
        k = hits[0]
        cause = '+'.join(key for key,flag in [('path',dev[k]>.12),('clearance',gaps[k]<.67)] if flag)
        require(not requested[k:].any(), 'guard bypass')
    for event in events:
        j = event['ms']//20
        if not event['permit'] or event['truth']:
            require(not event['permit'] and not requested[j:j+10].any(), 'person or permission')
        task = tasks[event['requested']]
        em = math.dist(pose[j,:2],task[1])
        ed = abs(math.degrees(wrap(task[2]-yaw(pose[j]))))
        require(abs(em-event['em'])<1e-9 and abs(ed-event['ed'])<1e-9,'event pose')
    replies = [receipt(v,tasks,state,pose) for v in data['feedback']]
    require(len(replies)==r['receipts'] and sum(v['accepted'] for v in replies)==r['accepted'],'count')
    require([x['index'] for x in replies]==list(range(len(replies))),'order')
    count = Counter(v['status'] for v in replies)
    case = ('dock_' if dock else '')+mode
    accepted = [v for v in replies if v['accepted']]
    def peak(k):
        return max((v[k] for v in accepted), default=None)
    guarded = bool(r['estimated_pass'] and len(tasks)==r['actions']
                   and not len(hits) and r['complete'] and r['wheels']==4 and not r['contact_issue']
                   and r['collision'] is None and r['min_person_gap_m']>0 and r['trigger_ms'] is not None
                   and r['stop_ms']<=2200 and r['resume_after_clear_ms']>=2000)
    passing = strict(guarded,[v['status'] for v in replies],len(tasks))
    summary = dict(case=case, layout=key, estimated_pass=int(r['estimated_pass']),
        truth_pass=int(passing), reason=(cause or ('false_accept' if r['estimated_pass'] and
        count['false_accept'] else r['reason'])), controller_reason=r['reason'], trip_ms=r['trip_ms'],
        actions=r['actions'], accepted=r['accepted'], receipts=r['receipts'], valid=count['valid'],
        false_accept=count['false_accept'],false_reject=count['false_reject'],rejected=count['rejected'],
        max_accepted_mm=peak('true_mm'),max_accepted_deg=peak('true_deg'),
        max_estimated_mm=peak('est_mm'),max_estimated_deg=peak('est_deg'),
        sample_ms=20,lag_ms=20*lag,sign=sign,sim_s=r['sim_s'],checks=r['checks'],
        peak_dev_mm=float(1000*dev.max()), min_gap_m=float(gaps.min()), collision=r['collision'],
        person_gap_m=r['min_person_gap_m'], stop_ms=r['stop_ms'], resume_ms=r['resume_after_clear_ms'],
        peak_observation_mm=float(np.linalg.norm(actual[:,:2]-pose[:,:2],axis=1).max()*1000),
        peak_observation_deg=float(np.abs(np.degrees(wrap(yaw(actual)-yaw(pose)))).max()),
        warm_dx_mm=float((pose[0,0]-raw[0,0])*1000),warm_dy_mm=float((pose[0,1]-raw[0,1])*1000),
        warm_dyaw_deg=math.degrees(wrap(yaw(pose[0])-yaw(raw[0]))))
    return summary, [dict(case=case, layout=key,**v) for v in replies]


def strict(guarded, statuses, actions):
    return bool(guarded and actions>0 and statuses==["valid"]*actions)


def verify(root, dock):
    version = json.loads((root/'plan.json').read_text())
    cases = ['mix_plus','mix_minus'] if dock else list(CASES)
    require(version['calibration']==dock and version['cases']=={k:list(CASES[k]) for k in cases}, 'modes')
    for name,digest in version['code'].items():
        require(sha(Path(__file__).with_name(name))==digest,'changed code')
    logs = json.loads((root/'runs.json').read_text())
    maps = {s['id']:s for s in unseen()}
    require([(r['mode'],r['id']) for r in logs]==[(k,i) for k in cases for i in maps], 'trial set')
    laps, checks = [], []
    for entry in logs:
        mode,key = entry['mode'],entry['id']
        folder = root/mode
        for kind,suffix in [('decision','.json'),('trajectory','.npz')]:
            require(sha(folder/(key+suffix))==entry[kind], 'archive hash mismatch')
        if mode=='zero':
            require(set(entry['matched'])=={'plant','command','requested','mit','axis','warm_rates'},'reference')
        row, details = inspect(maps[key],folder,mode,dock)
        row.update(trajectory=(folder/f'{key}.npz').relative_to(root.parent).as_posix(),
                   trajectory_sha256=entry['trajectory'], decision_sha256=entry['decision'])
        laps.append(row)
        checks.extend(details)
    return laps, checks


def aggregate(laps, rows):
    result = {}
    for case in dict.fromkeys(r['case'] for r in laps):
        group = [r for r in laps if r['case']==case]
        acc = [v for v in rows if v['case']==case and v['accepted']]
        false = [v for v in acc if v['status']=='false_accept']
        result[case] = dict(n=len(group), **{k:sum(r[k] for r in group) for k in
            ('estimated_pass','truth_pass','actions','receipts','accepted','valid','false_accept',
             'false_reject','rejected','checks')},
            outcomes=Counter(r['reason'] for r in group),
            false_laps=sum(r['estimated_pass'] and not r['truth_pass'] for r in group),
            false_position=sum(v['true_mm']>80 for v in false),
            false_yaw=sum(v['true_deg']>5 for v in false),
            false_inspections=sum(v['inspect'] for v in false),
            max_accepted_mm=max(v['true_mm'] for v in acc),
            max_accepted_deg=max(v['true_deg'] for v in acc),
            max_deviation_mm=max(r['peak_dev_mm'] for r in group),
            max_observation_mm=max(r['peak_observation_mm'] for r in group),
            max_observation_deg=max(r['peak_observation_deg'] for r in group),
            collisions=sum(r['collision'] is not None for r in group))
    return result


def export(path,rows):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, dest):
    laps,rows = verify(root/'基线与扰动',False)
    calibrated, rechecks = verify(root/'起点校准',True)
    laps.extend(calibrated)
    rows.extend(rechecks)
    summary = aggregate(laps,rows)
    dest.mkdir()
    export(dest/'逐圈.csv',laps)
    export(dest/'逐回执.csv',rows)
    export(dest/'异常回执.csv',[v for v in rows if v['status']!='valid'])
    write(dest/'汇总.json',summary)
    for case,item in summary.items():
        print(case,item)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
