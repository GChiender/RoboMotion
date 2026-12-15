"""Re-fit archived depth and audit terminal decisions without simulating or controlling."""
from pathlib import Path
import csv
import sys
import json
import math
import numpy as np

from s2r_coasting import inspect_stop as st
from . import approach_math as am
from .approach_source import ROOT, HERE, VERSIONS, CASES, sha, load, trace, evidence

need = st.require


def scans(keys, folder, scene, mon, obs, state, yaw, a, b):
    with np.load(folder/'monitor.npz') as f:
        stamps, depth, ticks = f['stamps'], f['depth'], f['ticks'][160:]
    start = 20*(a+1)
    need(ticks[a-1, 1] == 0 and ticks[a:b, 1].all() and
         np.array_equal(ticks[a:b, 0], obs[a:b, 0]+20), 'monitor window')
    gauge = st.watch.Watch()
    rows = []
    with st.matrix.scenario('lens'):
        gate = st.watch.GeometryGate(scene)
        for t in range(start, 20*b+1, 20):
            pair = None
            if t > start and (t-start) % 100 == 0:
                j, = np.flatnonzero(stamps[:, 0] == t)
                _, stamp, *prior = stamps[j]
                stamp = int(stamp)
                u = stamp//20
                need(stamp == t-100 and np.allclose(prior, obs[u, 2:5], atol=1.e-12, rtol=0), 'scan age')
                frame = dict(stamp_ms=stamp, calibration=st.matrix.optics.CAL, depth_mm=depth[j])
                pair = st.watch.observe(t, gate, frame, prior)
            verdict = gauge.update(t, True, pair)
            need(verdict == (mon['alarm'] if t == mon['first_alarm'] else None), 'veto time')
            if pair is None:
                continue
            fit = pair[2]
            if not rows:
                ref = fit
            turn = st.delta(fit['yaw_rad'], ref['yaw_rad'])
            m = am.margin(gauge.distance*1000, (ref['position_pad_m']+fit['position_pad_m'])*1000,
                          abs(turn), ref['yaw_pad_deg']+fit['yaw_pad_deg'], True)
            need(abs(m['bound_deg']-gauge.yaw) < 1.e-9 and abs(m['bound_mm']-1000*gauge.upper) < 1.e-8
                 and (m['failed'] == 'none') == (not verdict), 'drift')
            rows.append(dict(**keys, anchor_ms=start, stamp_ms=stamp, read_ms=t, alarm=verdict,
                             shift_deg=turn, anchor_pad_deg=ref['yaw_pad_deg'], last_pad_deg=fit['yaw_pad_deg'],
                             true_at_frame_deg=st.delta(yaw[u], yaw[a+1]),
                             true_at_read_deg=st.delta(yaw[t//20], yaw[a+1]),
                             true_at_frame_mm=1000*math.dist(state[u, :2], state[a+1, :2]), **m))
    need(rows and (mon['first_alarm'] is None or rows[-1]['read_ms'] == mon['first_alarm']), 'missing alarm')
    return rows


def arrivals(keys, doc, scene, images, obs, state, yaw, step):
    rows = []
    gate = st.land.GeometryGate(scene)
    need(len(images) == len(doc['geometry']), 'arrival images')
    for record, img in zip(doc['geometry'], images):
        t = record['ms']
        event, = [v for v in doc['events'] if v['ms'] == t]
        i = event['requested']
        if i+1 < step-1 or record['goal'] != [*doc['tasks'][i][1], doc['tasks'][i][2]]:
            continue
        k = t//20
        u = k-5
        need(np.allclose(record['prior'], obs[u, 2:5], atol=1.e-12, rtol=0), 'arrival prior')
        goal = record['goal']
        frame = dict(stamp_ms=t-100, calibration=st.land.CALIBRATION, depth_mm=img)
        fit = gate.check(t, frame, record['prior'], goal)
        m = am.margin(1000*fit['error_m'], 1000*fit['position_pad_m'], fit['error_deg'], fit['yaw_pad_deg'], False)
        ack = [r for r in doc['replies'] if r['index'] == i and r['ms'] == t and r['accepted']]
        need(fit == record['result'] and not fit['conflict'] and fit['age_ms'] == 100 and
             (m['failed'] == 'none') == fit['allow'] == bool(ack) == event['done'], 'absolute gate')
        rows.append(dict(**keys, step=i+1, inspect=int(doc['tasks'][i][3]), stamp_ms=t-100, read_ms=t,
                         accepted=int(bool(ack)), true_mm=math.dist(state[u, :2], goal[:2])*1000,
                         observed_mm=math.dist(obs[u, 2:4], goal[:2])*1000, signed_fit_deg=st.delta(fit['yaw_rad'], goal[2]),
                         true_deg=st.delta(yaw[u], goal[2]), observed_deg=st.delta(obs[u, 4], goal[2]),
                         read_true_deg=st.delta(yaw[k], goal[2]), read_true_mm=math.dist(state[k, :2], goal[:2])*1000,
                         conflict_mm=fit['prior_delta_m']*1000, conflict_deg=fit['prior_delta_deg'], **m))
    return rows


def station(keys, p, doc, case):
    panel = p.parent.parent/'panel.jsonl'
    events = [json.loads(x) for x in panel.read_text().splitlines()]
    last = doc['checks'][-1]
    tag = last['action_id']
    entries = [v for v in events if v.get('action') == tag]
    index = int(tag.split(':')[-1])
    acks = [v for v in doc['replies'] if v['id'] == tag and v['accepted']]
    signed = acks[0]['ms'] if acks else None
    photo = sha(p.with_name('station3.png'))
    need(case['panel'] == sha(panel) and case['lights'][2] == photo and len(doc['checks']) == 3 and
         doc['tasks'][index][3] and entries[0]['kind'] == last['predicted'] == 'normal' and
         entries[0]['ms'] == last['ms'] and entries[0]['step'] == index and
         [v['ms'] for v in entries if v['kind'] == 'consumed'] == [v['ms'] for v in acks], 'receipt')
    return dict(photo_step=index+1, photo_ms=last['ms'], classification=last['predicted'],
                signed_ms=signed, station3_sha256=photo, action_id=tag)


def one(arm, site, group, step):
    p = trace(arm, site, group)
    folder = p.parent.parent
    spec = load(VERSIONS[arm]/group/'设计.json')
    scene = spec['cases'][p.relative_to(VERSIONS[arm]/group).parts[0]]['cfg']['maps'][site]
    case = load(folder/'case.json')
    doc = load(p.with_name('review.json'))
    mon = load(folder/'monitor.json')
    reason = doc['reason']
    need(spec['device'] is False and doc['layout'] == site and mon['trace'] == case['npz'] == sha(p)
         and case['decision'] == sha(p.with_name('review.json')) and mon['monitor'] == sha(folder/'monitor.npz')
         and mon['reason'] == reason, 'case binding')
    obs, cmd, req, state, _, _, _, _, _, _, depth, yaw = st.motion(p, doc)
    with np.load(folder/'async.npz') as f:
        gyro = f['gyro'][159:-1]
    with np.load(folder/'hold.npz') as f:
        xy, angular = f['peak_xy'][160:], f['peak_spin'][160:]
    review = next((e for e in doc['events'] if e['status'] == 'REVIEW'), None)
    if review:
        need(review['local_fault'] == reason and not any(e['permit'] for e in doc['events']
             if e['ms'] >= review['ms']), 'review')
    else:
        need(reason == 'complete', 'reason')
    windows = am.zero_windows(cmd, obs[:, 1], step)
    keys = dict(site=site, group=group, arm=arm)
    station3 = station(keys, p, doc, case)
    geo = arrivals(keys, doc, scene, depth, obs, state, yaw, step)
    rows, relative, timeline = [], [], []
    for hold, (a, limit) in enumerate(windows, 1):
        ident = dict(**keys, hold=hold)
        b = review['ms']//20 if review else limit
        need(a < b <= limit and not cmd[a:limit].any(), 'hold')
        scans_now = scans(ident, folder, scene, mon, obs, state, yaw, a, b)
        relative.extend(scans_now)
        target = doc['tasks'][step-1]
        goal, h = target[1:3]
        peak = max(scans_now, key=lambda z: z['bound_deg'])
        # State k is the boundary before command k, with 40 substeps in the preceding interval.
        for k in range(a-6, min(b+1, len(obs))):
            est = am.estimate(obs, gyro, k)
            timeline.append(dict(**ident, t_ms=20*k, from_zero_ms=20*(k-a), step=int(obs[k, 1])+1,
                cmd_x=cmd[k, 0], cmd_y=cmd[k, 1], cmd_yaw=cmd[k, 2],
                requested_peak=abs(req[k]).max(), visible_stop=int(obs[k, 6]), permitted=int(obs[k, 17]),
                est_x=obs[k, 2], est_y=obs[k, 3], true_x=state[k, 0], true_y=state[k, 1],
                est_goal_mm=1000*math.dist(obs[k, 2:4], goal), true_goal_mm=1000*math.dist(state[k, :2], goal),
                pose_gap_mm=1000*math.dist(obs[k, 2:4], state[k, :2]),
                est_goal_deg=st.delta(obs[k, 4], h), true_goal_deg=st.delta(yaw[k], h),
                yaw_gap_deg=st.delta(obs[k, 4], yaw[k]), true_from_zero_deg=st.delta(yaw[k], yaw[a]),
                gyro_ms=int(gyro[k, 1]), gz=obs[k, 5], true_body_wz=state[k, 12],
                true_mm_s=1000*np.linalg.norm(state[k, 7:9]), true_spin=np.linalg.norm(state[k, 10:13]),
                physical_peak_mm_s=xy[k-25:k].max()*1000, physical_peak_spin=angular[k-25:k].max(), **est))
        # A relative veto interrupts the current peak update before the event is logged.
        e = review if review else next((x for x in reversed(doc['events']) if x['ms'] <= b*20), None)
        k = e['ms']//20 - int(reason == 'drift_rotation')
        if k < len(obs):
            check = am.estimate(obs, gyro, k)
            need(abs(check['observed_mm_s']-e['observed_peak']*1000) < 1.e-8
                 and abs(check['observed_wz']-e['observed_spin']) < 1.e-9, 'peak clock')
        local = [x for x in timeline if x['hold'] == hold and x['from_zero_ms'] >= 0]
        first = next((x['t_ms'] for x in local if x['speed_ok']), None)
        r = dict(**ident, reason=reason, zero_step=step, goal_x=goal[0], goal_y=goal[1], goal_deg=np.degrees(h),
                 zero_ms=a*20, until_ms=b*20, end_ms=len(cmd)*20, first_speed_ok_ms=first,
                 review_ms=review['ms'] if review else None, failed_step=e['requested']+1 if review else None,
                 skill=e['action']['skill'], target=e['action'].get('target'), accepted=len(doc['replies']),
                 total=len(doc['tasks']), changed_step=len(doc['tasks'])-1, max_step=int(obs[:, 1].max())+1,
                 peak_log_ms=k*20, log_peak_mm_s=e['observed_peak']*1000, log_spin=e['observed_spin'],
                 peak_watch_ms=peak['read_ms'], peak_watch_deg=peak['bound_deg'], peak_watch_mm=peak['bound_mm'],
                 previous_deg=scans_now[-2]['bound_deg'] if review else None,
                 true_zero_deg=st.delta(yaw[a], h), true_end_deg=st.delta(yaw[b], h),
                 true_change_deg=st.delta(yaw[b], yaw[a]), true_mm=1000*math.dist(state[b, :2], goal),
                 **station3, trace_sha256=sha(p), trace=str(p.relative_to(ROOT)))
        rows.append(r)
    need(rows and (reason != 'geometry_outside_arrival' or
         (geo[-1]['failed'] == 'angle' and geo[-1]['read_ms'] == review['ms'] and
          not station3['signed_ms'] and geo[-2]['accepted'])), 'decision')
    print(site, group, arm, len(rows), rows[-1]['peak_watch_deg'], rows[-1]['true_change_deg'], flush=True)
    return rows, geo, relative, timeline


def compare(site, group, source, arm):
    p, q = (trace(version, site, group) for version in (source, arm))
    first, second = (load(x.with_name('review.json')) for x in (p, q))
    a, b = first['tasks'], second['tasks']
    differences = [i+1 for i, (before, after) in enumerate(zip(a, b, strict=True)) if before != after]
    need(differences == ([len(b)-1] if arm == 'shift' else []), 'change scope')
    with np.load(p) as x, np.load(q) as y:
        stamps = {name+'_prefix_ms': 20*am.prefix(x[name], y[name])
                  for name in ('requested', 'command', 'mit', 'plant')}
        length, end = len(x['command'])*20, len(y['command'])*20
        k = np.flatnonzero(y['observations'][:, 1] == len(b)-2)
        if arm == 'shift':
            need(min(stamps.values()) >= (20*k[0] if len(k) else end), 'premature difference')
        if group == '单穿':
            need(set(stamps.values()) == {length} and end == length and not len(k), 'different trajectory')
        unknown1 = np.flatnonzero(x['observations'][:, 11])
        unknown2 = np.flatnonzero(y['observations'][:, 11])
    return dict(site=site, group=group, prior=source, arm=arm, before_ms=length, after_ms=end,
                **stamps, changed_step=differences[0] if differences else None,
                reached_ms=20*k[0] if len(k) else None, identical_hash=int(sha(p) == sha(q)),
                old_camera_block_ms=int(20*unknown1[0]) if len(unknown1) else None,
                camera_block_ms=int(20*unknown2[0]) if len(unknown2) else None,
                restarts_before=json.dumps(first['restarts']), restarts_after=json.dumps(second['restarts']))


def main(dest):
    need(evidence() == load(HERE/'依据.json'), 'source hashes')
    data = [one(arm, *case) for case in CASES for arm in VERSIONS]
    comparisons = [compare(site, group, a, b) for site, group, _ in CASES
                   for a, b in [('base', 'lit'), ('lit', 'shift')]]
    dest.mkdir(exist_ok=False)
    tables = [[x for batch in data for x in batch[i]] for i in range(4)] + [comparisons]
    standing = []
    for episode in tables[0]:
        ident = {k: episode[k] for k in ('site', 'group', 'arm', 'hold')}
        window = [r for r in tables[3] if all(r[k] == v for k, v in ident.items())]
        summary = am.pause(window)
        need(summary['first_est_ms'] == episode['first_speed_ok_ms'], 'estimated stop')
        standing.append(dict(**ident, **summary, max_pose_gap_mm=max(r['pose_gap_mm'] for r in window),
                             max_yaw_gap_deg=max(abs(r['yaw_gap_deg']) for r in window)))
    tables.append(standing)
    for title, records in zip(['动作', '到点', '监视', '逐拍', '对照', '站稳'], tables):
        with (dest/(title+'.csv')).open('x', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(records)
        print(title, len(records), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
