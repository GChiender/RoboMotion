"""Re-evaluate recorded virtual ranges. No simulation or policy calls."""
import csv
import json
import sys
from hashlib import sha256
from math import degrees, dist
from pathlib import Path

import numpy as np
from s2r_jointloop import land
from s2r_jointpatrol.arrival_score import time_series
from .arrival_math import drift, limits

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'unit_tests/task_p30w_s2r_foresight/main/原路'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(group, site, hashes):
    def record(path):
        digest = sha256(path.read_bytes()).hexdigest()
        hashes[str(path.relative_to(ROOT))] = digest
        return digest

    design = SOURCE / group / '设计.json'
    scores = SOURCE / '核验' / (group + '.csv')
    record(design)
    record(scores)
    plan = json.loads(design.read_text())
    with scores.open(encoding='utf-8-sig') as f:
        row, = [r for r in csv.DictReader(f) if r['site'] == site]
    trace = SOURCE / row['source']
    log = trace.with_name('review.json')
    require(trace.resolve().is_relative_to(SOURCE / group) and plan['device'] is False, 'source')
    require(record(trace) == row['trace'] and record(log) == row['log'], 'digest')
    doc = json.loads(log.read_text())
    require(doc['layout'] == site and doc['reason'] == row['reason'], 'identity')
    scene = plan['cases'][row['batch']]['cfg']['maps'][site]
    gate = land.GeometryGate(scene)
    ob, req, cmd, depth, truth = time_series(trace)
    require(len(depth) == len(doc['geometry']), 'depth count')
    result = []
    skipped = 0
    for i, x in enumerate(doc['geometry']):
        t = x['ms']
        k = t // 20
        j = k - 5
        require(t % 20 == 0 and 0 <= j < k <= len(ob), 'clock')
        require(np.allclose(x['prior'], ob[j, 2:5], rtol=0, atol=1e-12), 'prior')
        frame = dict(stamp_ms=t-100, depth_mm=depth[i], calibration=land.CALIBRATION)
        f = gate.check(t, frame, x['prior'], x['goal'])
        require(f == x['result'] and f['age_ms'] == 100 and not f['conflict'], 'range replay')
        pos, yaw = limits(f['error_m'], f['position_pad_m'], f['error_deg'], f['yaw_pad_deg'])
        require((pos and yaw) == f['allow'], 'gate')
        event, = [e for e in doc['events'] if e['ms'] == t]
        n = event['requested']
        station, xy, h, inspect = doc['tasks'][n]
        if event['status'] == 'RUNNING':
            require(group == '单穿' and i == 0 and n == 0 and f['allow'], 'restart')
            skipped += 1
            continue
        require([*xy, h] == x['goal'], 'goal')
        ack = [r for r in doc['replies'] if r['ms'] == t and r['index'] == n and r['accepted']]
        require(len(ack) == int(f['allow']), 'ack')
        if not f['allow']:
            require(event['local_fault'] == 'geometry_outside_arrival' == row['reason']
                    and t == int(row['review_ms']) and n == int(row['signed'])
                    and pos and not yaw and event['status'] == 'REVIEW', 'first fault')
        if not inspect and not (n+1 < len(doc['tasks']) and doc['tasks'][n+1][3]):
            continue
        check, = [c for c in doc['checks'] if c['station'] == station+1]
        if inspect:
            prev = result[-1]
            start = prev['ms'] // 20
            require(prev['task'] == n and start*20 < check['ms'] <= t
                    and check['expected'] == check['predicted'], 'panel')
            require(not cmd[start:k].any() and not req[start:k].any(), 'nonzero velocity')
        result.append(dict(site=site, group=group, station=station+1, task=n+1,
            total=len(doc['tasks']), action='inspect' if inspect else 'arrive',
            ms=t, exposure_ms=t-100, goal_x=xy[0], goal_y=xy[1], goal_deg=degrees(h),
            panel_ms=check['ms'] if inspect else '', panel=check['predicted'] if inspect else '',
            raw_mm=1000*f['error_m'], pad_mm=1000*f['position_pad_m'],
            bound_mm=1000*(f['error_m']+f['position_pad_m']),
            raw_deg=f['error_deg'], pad_deg=f['yaw_pad_deg'],
            bound_deg=f['error_deg']+f['yaw_pad_deg'],
            over_deg=f['error_deg']+f['yaw_pad_deg']-5.,
            fit_deg=degrees(f['yaw_rad']), exposure_sim_deg=degrees(truth[j, 2]),
            exposure_sim_error_deg=drift(h, truth[j, 2]), decision_sim_error_deg=drift(h, truth[k, 2]),
            sim_displacement_mm=1000*dist(truth[start,:2],truth[k,:2]) if inspect else '',
            sim_drift_deg=drift(truth[start,2],truth[k,2]) if inspect else '',
            zero_ticks=k-start if inspect else '', accepted=len(ack), reason=f['reason']))
    require(len(result) == 6 and result[-1]['task'] == 25 and
            bool(result[-1]['accepted']) == (group == '空场'), 'station coverage')
    return result, len(depth), skipped


def table(p, rows):
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v, 9) if isinstance(v, float) else v for k,v in row.items()})


def main(out):
    hashes, rows, contrasts = {}, [], []
    count = skipped = 0
    for site in ('J504','J506'):
        for group in ('空场','单穿'):
            batch, n, s = audit(group, site, hashes)
            count += n
            skipped += s
            rows.extend(batch)
            a, b = batch[-2:]
            if group == '空场':
                ref_a, ref_b = a, b
            require(all(a[k] == b[k] == ref_a[k] == ref_b[k] for k in
                        ('goal_x','goal_y','goal_deg','station')), 'comparison')
            contrasts.append(dict(site=site, group=group, arrival_ms=a['ms'], inspect_ms=b['ms'],
                arrival_bound_deg=a['bound_deg'], inspect_bound_deg=b['bound_deg'],
                hold_change_deg=b['bound_deg']-a['bound_deg'], sim_drift_deg=b['sim_drift_deg'],
                sim_displacement_mm=b['sim_displacement_mm'], zero_ticks=b['zero_ticks'],
                arrival_minus_empty_deg=a['bound_deg']-ref_a['bound_deg'],
                inspect_minus_empty_deg=b['bound_deg']-ref_b['bound_deg'],
                over_deg=b['over_deg'], bound_mm=b['bound_mm'], accepted=b['accepted']))
    table(out/'停靠.csv', rows)
    table(out/'差异.csv', contrasts)
    summary = dict(device=False, integration=False, source_sha256=hashes,
                   limit_mm=80, limit_deg=5, geometry_replayed=count, restart_checks=skipped,
                   station_rows=len(rows), rejected=[r for r in rows if not r['accepted']])
    (out/'摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
