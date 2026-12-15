"""Read-only, standalone comparison of three registered simulated trajectories."""
import base64
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ARMS = ('0', '4', '5.5')
TICK = 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def index(rows, *keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in result, f'duplicate {key}')
        result[key] = row
    return result


def flag(row, key):
    require(row[key] in ('0', '1'), key)
    return row[key] == '1'


def metric(x):
    if x == '':
        return None
    value = float(x)
    require(math.isfinite(value) and value >= 0, 'invalid distance')
    return round(value, 2)


def checked_file(base, path, digest):
    require(path.resolve() == path and path.is_relative_to(base) and path.is_file(), 'source path')
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'changed ' + path.name)
    return path


def position_record(base, trial, mode):
    site = trial['site']
    raw, = csv_rows(base / '核验' / '单穿.csv')
    require(raw['site'] == site and raw['provider'] == mode == trial['mode']
            and raw.get('device', '0') == '0' and raw['trace'] == trial['trace'], 'wrong case')
    source = raw['source']
    suffix = f"试验/{trial['arm']}/ok/{site}/{source}"
    require(trial['source'] in (source, suffix) and Path(source).name == 'trace.npz', 'trajectory reference')
    require(all(raw[k] == trial[k] for k in ('unknown', 'complete', 'reason')), 'changed outcome')
    require(flag(trial, 'qualified') == flag(raw, 'qualified'), 'changed historical score')
    if flag(trial, 'complete'):
        require(metric(trial['home_mm']) == metric(raw['home_mm']), 'home error mismatch')
    path = checked_file(base, base / source, raw['trace'])
    rgb, = base.rglob(site + '-rgb.npz')
    checked_file(base, rgb, raw['rgb'])
    if 'rgb' in trial:
        require(raw['rgb'] == trial['rgb'], 'RGB reference')
    with np.load(path, allow_pickle=False) as data:
        xy = data['plant'][:, :2]
    require(xy.ndim == 2 and xy.shape[1] == 2 and len(xy) and np.isfinite(xy).all()
            and np.max(np.abs(xy)) < 32.767, 'invalid positions')
    require(int(raw.get('end_ms', len(xy)*TICK)) == len(xy)*TICK, 'clock mismatch')
    return path, xy


def photograph(path, row, end_ms):
    station, ms = int(row['station']), int(row['at_ms'])
    require(station in (1, 2, 3) and ms % TICK == 0 and TICK <= ms <= end_ms, 'station or clock')
    photo = checked_file(path.parent, path.with_name(f'station{station}.png'), row['photo'])
    content = photo.read_bytes()
    require(content.startswith(b'\x89PNG\r\n\x1a\n'), 'not PNG')
    return dict(id=station, ms=ms, ok=flag(row, 'approved'),
                image=base64.b64encode(content).decode('ascii'),
                truth=metric(row.get('truth_receipt_mm','')),
                reached=flag(row, 'truth_reached') if 'truth_reached' in row else None,
                angle=round(float(row['truth_receipt_deg']),2) if row.get('truth_receipt_deg') else None,
                pos=metric(row['receipt_mm']), drift=metric(row['drift_mm']))


def summarize(trial, xy, reference, photos):
    complete = flag(trial, 'complete')
    approved = int(trial['approvals'])
    unknown = int(trial['unknown'])
    qualified = flag(trial, 'qualified')
    home = metric(trial['home_mm'])
    require(unknown >= 0 and approved == sum(p['ok'] for p in photos), 'approval mismatch')
    require(not qualified or (complete and approved == 3 and unknown == 0), 'inconsistent pass')
    n = min(len(reference), len(xy))
    distances = np.linalg.norm((xy[:n] - reference[:n])*1000, axis=1)
    peak = int(distances.argmax())
    binary = np.rint(xy*1000).astype('<i2').tobytes()
    return dict(arm=trial['arm'], count=len(xy), record=base64.b64encode(binary).decode('ascii'),
                photos=photos, approvals=approved, ok=qualified, complete=complete, missing=unknown,
                reason=trial['reason'], home=home if complete else None, end=TICK*len(xy),
                trueHome=metric(trial.get('home_truth_mm','')) if complete else None,
                peak=round(float(distances[peak]), 2), peakMs=TICK*(peak+1), sharedMs=TICK*n)


def pack(root):
    root = Path(root).resolve()
    bank = json.loads((root/'新布局.json').read_text())
    require(bank['device'] is False and tuple(bank['arms']) == ARMS, 'offline scope')
    sites = index(bank['table'], 'site')
    source = root / '巡检'
    tasks = index(csv_rows(source/'工单.csv'), 'site')
    trials = index(csv_rows(source/'执行.csv'), 'site', 'arm')
    visits = index(csv_rows(source/'到站.csv'), 'site', 'arm', 'station')
    require(sites and set(sites) == set(tasks) == {(s,) for s in bank['maps']}, 'roster')
    require(set(trials) == {(s, arm) for s, in sites for arm in ARMS}, 'missing trajectory')
    require(all((s, arm) in trials and st in ('1', '2', '3') for s, arm, st in visits), 'orphan station')
    result = []
    for (site,), row in sites.items():
        task = tasks[site,]
        scene = bank['maps'][site]
        mode = task['mode']
        require(scene['id'] == site and row['mode'] == mode and mode in ('hybrid', 'gpt')
                and len(scene['points']) == 3, 'map or branch')
        runs = []
        for arm, digest_key in zip(ARMS, ('base', 'candidate', 'stress'), strict=True):
            trial = trials[site, arm]
            if digest_key in task:
                require(task[digest_key] == trial['trace'], 'ticket trace mismatch')
            if 'shape_sha256' in task:
                require(task['shape_sha256'] == row['shape_sha256'], 'different layout')
            base = root / '试验' / arm / 'ok' / site
            path, xy = position_record(base, trial, mode)
            if arm == '0':
                reference = xy
            photos = [photograph(path, visits[key], TICK*len(xy)) for key in
                      [(site, arm, k) for k in ('1', '2', '3')] if key in visits]
            runs.append(summarize(trial, xy, reference, photos))
        missed = [r['arm'] for r in runs if not r['ok']]
        rejected = [] if task['rejected'] == 'none' else task['rejected'].split('|')
        require(set(missed) <= set(rejected) <= set(ARMS) and len(set(rejected)) == len(rejected)
                and flag(task, 'approved') == (not rejected), 'review status')
        result.append(dict(site=site, title=scene['label'], mode=mode, runs=runs, passed=not rejected,
                           rejected=rejected, area=scene['size'], start=scene['start'],
                           points=scene['points'], boxes=scene['boxes']))
    return result


def render(root):
    payload = json.dumps(pack(root), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    require(template.count('@@PAYLOAD@@') == 1, 'template key')
    return template.replace('@@PAYLOAD@@', payload.replace('<', r'\u003c'))
