"""Offline illustrated reconstruction of scored patrols. No simulation or device imports."""
from base64 import b64encode
from collections import Counter
import csv
from hashlib import sha256
import json
import io
import math
from pathlib import Path

import numpy as np

REGULAR = {
    'guard_empty_clear_forecast': 'empty',
    'guard_once_late_forecast': 'once',
    'guard_return_late_forecast': 'return',
}
FAULTS = {
    'guard_test_red1': (1, '首站红灯'),
    'guard_test_falsegreen': (2, '假绿干扰'),
    'guard_test_stuck': (2, '故障仍显示绿灯'),
    'guard_test_replay': (2, '重放前站图像'),
}
LAYERS = ('upstream', 'graph', 'enabled', 'cmd', 'body')
TIMES = ('wide_ms', 'graph_hold_ms', 'local_hold_ms', 'near_ms', 'entry_ms', 'appearance_ms',
         'resume_ms', 'review_ms', 'local_span_ms', 'graph_span_ms', 'alert_span_ms', 'end_ms')


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(data, digest):
    need(sha256(data).hexdigest() == digest, 'digest mismatch')
    return data


def source(root, name):
    p = (root/name).resolve()
    need(p.is_relative_to(root) and p.name == 'trace.npz', 'not an evidence path')
    return p


def classify(passed, complete, reason):
    need(bool(complete) == (reason == 'complete') and (complete or not passed), 'invalid outcome')
    if passed:
        return '通过'
    if complete:
        return '完成未过'
    if reason in ('hold_timeout', 'action_timeout'):
        return '超时待核'
    return '未完成'


def alarm_result(stations, target):
    shot = next((r for r in stations if r['n'] == target), None)
    if shot is None:
        return '未到故障站'
    need(shot['expected'] == 'alarm', 'wrong fault label')
    if shot['signed'] is not None:
        return '故障误签'
    return '正确拒签' if shot['reason'] in ('panel_unreadable', 'panel_alarm') else '未确认'


def batch_key(batch):
    if batch in FAULTS:
        return 'fault'
    need(batch in REGULAR, 'unexpected batch')
    return REGULAR[batch]


def roster(rows, n):
    pairs = {(r['site'], r['batch']) for r in rows}
    need(len(pairs) == len(rows) == n, 'missing or duplicate episodes')
    return pairs


def periods(values):
    """Half-open active intervals on the same 20 ms control grid as the grade."""
    m = np.asarray(values, dtype=bool)
    return (20*np.flatnonzero(np.diff(np.r_[False, m, False]))).reshape(-1, 2).tolist()


def margin(intervals, boundary, end):
    last = max([min(b, math.ceil(end/20)*20) for a, b in intervals if a < end], default=0)
    return boundary-last


def route(q):
    """20 ms through the first 20 s, then 100 ms plus the exact endpoint. Millimetres and mrad."""
    need(q.ndim == 2 and q.shape[1] == 7 and len(q) and np.isfinite(q).all(), 'state')
    sample = np.unique(np.r_[np.arange(min(1001, len(q))), np.arange(1000, len(q), 5), len(q)-1])
    a = q[sample]
    w, x, y, z = a[:, 3:7].T
    need(np.max(abs(w*w+x*x+y*y+z*z-1.)) < 1.e-5, 'heading')
    heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    data = np.rint(np.c_[a[:, :2], heading] * 1000)
    need(abs(data).max() < 32768, 'coordinate range')
    return b64encode(data.astype('<i2').tobytes()).decode('ascii')


def embed(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')


def witness(check, journal, replies, end):
    """A new observation may remain unsigned if arrival verification fails."""
    action = check['action_id']
    notes = [r for r in journal if r['action'] == action]
    replies = [r for r in replies if r['accepted'] is True]
    accepted = [r for r in replies if r['id'] == action]
    pred, expected = check['predicted'], check['expected']
    need(notes and notes[0]['ms'] == check['ms'] and expected in ('normal', 'alarm'), 'observation')
    signed, reason = None, ''
    if pred == 'normal':
        need(notes[0]['kind'] == 'normal', 'prediction')
        if accepted or len(notes) > 1:
            need(len(accepted) == 1 and len(notes) == 2 and notes[1]['kind'] == 'consumed' and
                 notes[0]['step'] == notes[1]['step'] == accepted[0]['index'] and
                 accepted[0]['ms'] == notes[1]['ms'] and 0 <= notes[1]['ms']-check['ms'] <= 3000,
                 'invalid receipt')
            signed = notes[1]['ms']
            result = '故障误签' if expected == 'alarm' else '正常签收'
        else:
            need(end != 'complete', 'incomplete ledger')
            result = '已读未签'
    else:
        reason = 'panel_alarm' if pred == 'alarm' else 'panel_unreadable'
        need(pred in ('alarm', 'unknown') and len(notes) == 1 and
             notes[0]['kind'] == 'review' and reason == notes[0]['reason'] == end and
             all(r['ms'] < check['ms'] for r in replies) and not accepted, 'invalid rejection')
        result = '正确拒签' if expected == 'alarm' else '正常拒签'
    return dict(n=check['station'], ms=check['ms'], expected=expected, predicted=pred,
                result=result, signed=signed, reason=reason, action=action)


def photos(path, doc, case, images):
    ledger = verify((path.parent.parent/'panel.jsonl').read_bytes(), case['panel'])
    start, *journal = [json.loads(line) for line in ledger.splitlines()]
    checks = doc['checks']
    need(start['kind'] == 'started' and
         len(checks) == len(case['lights']) == len(list(path.parent.glob('station*.png'))) <= 3 and
         all(x['action'] in {c['action_id'] for c in checks} for x in journal), 'station ledger')
    records = []
    for i, (check, digest) in enumerate(zip(checks, case['lights']), 1):
        need(check['station'] == i, 'station order')
        blob = verify((path.parent/f'station{i}.png').read_bytes(), digest)
        need(blob.startswith(b'\x89PNG\r\n\x1a\n'), 'not png')
        images[digest] = b64encode(blob).decode('ascii')
        records.append(dict(witness(check, journal, doc['replies'], doc['reason']), digest=digest))
    return records


def number(row, key):
    raw = row[key]
    if raw is None or raw == '':
        return None
    value = float(raw)
    need(math.isfinite(value), 'invalid '+key)
    return int(value) if value.is_integer() else value


def grade_rows(scores, group, name):
    manifest = json.loads((scores/(group+'.json')).read_bytes())
    need(manifest['device'] is False and manifest['group'] == group, 'non-simulation')
    file = name+'.csv'
    data = verify((scores/file).read_bytes(), manifest['files'][file])
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))
    if group == name:
        need(len(rows) == manifest['missions'], 'incomplete scores')
    return rows


def timeline(row, path, events, times):
    with np.load(path, allow_pickle=False) as trace:
        body = np.vstack((trace['warm'][-1, :7], trace['plant'][:, :7]))
        flags = trace['observations']
        speed = trace['command']
        need(trace['columns'][17] == 'permitted' and trace['columns'][7] == 'blocked', 'signals')
    n = len(speed)
    need(n*20 == times['end_ms'] and len(body) == n+1 and
         np.array_equal(flags[:, 0], 20*np.arange(n)), 'trajectory time')
    raw = path.parents[1]/'hold.npz'
    verify(raw.read_bytes(), row['peaks'])
    with np.load(raw, allow_pickle=False) as z:
        peak, spin = z['peak_xy'][160:], z['peak_spin'][160:]
    need(len(peak) == len(spin) == n and np.isfinite(peak+spin).all(), 'peaks')
    mt = np.array([e['ms'] for e in events])
    need(mt[0] == 0 and np.all(np.diff(mt) > 0), 'agent time')
    count = min(1000, n)
    take = mt.searchsorted(20*np.arange(count), side='right')-1
    masks = [np.array([e['upstream'] for e in events])[take], np.array([e['permit'] for e in events])[take],
             flags[:count, 17] > .5, speed[:count].any(axis=1), (peak[:count] > .01) | (spin[:count] > .05)]
    fixed = []
    for name, mask in zip(LAYERS, masks):
        active = periods(mask)
        lead = number(row, name+'_fixed_ms')
        if int(row['covered']):
            at = times['appearance_ms']
            entry = times['entry_ms']
            boundary = at if entry is None else min(at, entry)
            need(at+3980 <= 20*count and margin(active, boundary, at+3980) == lead, 'lead '+name)
        fixed.append(dict(lead=lead, intervals=active, overlap=number(row, name+'_overlap_ms')))
    if int(row['covered']):
        need(int(row['strict500']) == int(min(g['lead'] for g in fixed) >= 500), '500 ms')
    return route(body), fixed


def read_task(root, row, layout, condition, images):
    path = source(root, row['source'])
    verify(path.read_bytes(), row['trace'])
    doc = json.loads(verify(path.with_name('review.json').read_bytes(), row['log']))
    case = json.loads(verify((path.parents[1]/'case.json').read_bytes(), row['case_sha']))
    site, batch, reason = row['site'], row['batch'], row['reason']
    kind = batch_key(batch)
    need(case['site'] == doc['layout'] == site and doc['reason'] == reason == case['end']
         and case['fixture'] == 'external:'+batch and case['decision'] == row['log']
         and case['npz'] == row['trace'] and case['mode'] == row['provider'] and
         case['acks'] == int(row['signed']) == sum(x['accepted'] is True for x in doc['replies']) and
         case['n'] == int(row['steps']) == len(doc['tasks']) == layout['steps'] and
         case['ms'] == int(row['end_ms']) and int(row['device']) == 0, 'case '+site)
    need([a[1] for a in doc['tasks'] if not a[3]] == layout['route'][1:], 'displaced route')
    np.testing.assert_allclose([a[1] for a in doc['tasks'] if a[3]], layout['stations'], atol=1e-9, rtol=0)
    time = {k: number(row, k) for k in TIMES}
    actor = None
    if kind in ('once', 'return'):
        need(condition['target'] and condition['start']+condition['at'] == time['appearance_ms']
             == layout['late'] and int(row['extended']) == 1, 'target time')
        actor = dict(anchor=condition['anchor'], side=condition['side'], distance=condition['distance'])
    line, layers = timeline(row, path, doc['events'], time)
    visits = photos(path, doc, case, images)
    need(sum(x['result'] == '正确拒签' for x in visits) == int(row['refusal']) and
         sum(x['result'] == '故障误签' for x in visits) == int(row['alarm_signed']) and
         sum(x['expected'] == 'alarm' for x in visits) == int(row['fault_seen']), 'receipt mismatch')
    passed, complete = int(row['passed']), int(row['complete'])
    outcome = classify(passed, complete, reason)
    fault = None
    if kind == 'fault':
        target, name = FAULTS[batch]
        fault = dict(name=name, station=target, verdict=alarm_result(visits, target))
    return dict(site=site, kind=kind, batch=batch, mode=row['provider'], actor=actor, states=line,
                reason=reason, outcome=outcome, passed=passed, complete=complete, strict=number(row, 'strict500'),
                covered=int(row['covered']), clock=time, layers=layers, fault=fault, visits=visits,
                steps=case['n'], signed=case['acks'], gap=number(row, 'gap_mm'), home=number(row, 'home_mm'),
                heading=number(row, 'heading_deg'), frames=int(row['frames']), exposures=int(row['exposures']),
                trace=row['trace'], log=row['log'], panel=case['panel'], peaks=row['peaks'], case=row['case_sha'])


def layout_record(bank, row):
    s = row['site']
    m, closure = bank['maps'][s], bank['closures'][s]
    plan = [m['start']]+sum(closure['legs'], [])
    need(len(plan)+2 == int(row['steps']) and len(m['points']) == 3 and m['family'] == row['family']
         and m['label'] == row['label'] and m['id'] == s, 'layout')
    return dict(site=s, family=m['family'], label=m['label'], shape=row['shape_sha256'], grid=row['grid_cm'],
                size=m['size'], start=m['start'], boxes=m['boxes'], cells=closure['cells'],
                stations=m['points'], route=plan, late=int(row['late']), steps=int(row['steps']), runs={})


def collect(root):
    root = Path(root).resolve()
    scores = root/'核验'
    bank_blob = (root/'地图.json').read_bytes()
    bank = json.loads(bank_blob)
    design = json.loads((scores/'新图.json').read_bytes())['design']
    spec = json.loads(verify((root/'新图/设计.json').read_bytes(), design))
    need(bank['device'] is spec['device'] is False and spec['group'] == '新图', 'non-simulation')
    verify(bank_blob, spec['final']['layout'])
    rows = grade_rows(scores, '新图', '布局')
    need(len(bank['table']) == len(rows) == 32 and
         all(len({r[k] for r in rows}) == len(rows) for k in ('site', 'grid_cm', 'shape_sha256')), 'layouts')
    by_site = {r['site']: r for r in rows}
    sites, images = {}, {}
    for ref in bank['table']:
        s = ref['site']
        need(all(str(v) == by_site[s][k] for k, v in ref.items()), 'changed layout')
        sites[s] = layout_record(bank, ref)
    regular = grade_rows(scores, '新图', '新图')
    faults = grade_rows(scores, '面板', '面板')
    need(roster(regular, 96) == {(s, b) for s in sites for b in REGULAR}
         == {(e[1], e[0]) for e in spec['jobs']} and len(spec['jobs']) == 96, 'regular scope')
    roster(faults, 8)
    need(Counter(r['batch'] for r in faults) == Counter({k: 2 for k in FAULTS})
         and len({r['site'] for r in faults}) == 8, 'fault assignments')
    for row in regular+faults:
        s, b = row['site'], row['batch']
        cfg = spec['cases'][b]['cfg'] if b in REGULAR else None
        condition = cfg['conditions'][row['kind']][s] if cfg else None
        t = read_task(root, row, sites[s], condition, images)
        sites[s]['runs'][t['kind']] = t
    return dict(sites=sites, images=images, bank=spec['final']['layout'])


def render(root):
    return Path(__file__).with_suffix('.html').read_text(encoding='utf8').replace('__DATA__', embed(collect(root)))
