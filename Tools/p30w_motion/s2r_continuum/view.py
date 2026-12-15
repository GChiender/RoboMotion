"""Build the single-file continuum explorer from audited, offline tables."""
import json
import sys
from pathlib import Path

import numpy as np

from .core import HERE, read, require, sha


def encode(data):
    return json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')


def station_log(rows, captures, fault, end):
    """Unconfirmed photographs never earn station credit, even past the nominal reply time."""
    n = len(rows)
    require(0 <= n <= len(captures) <= min(3, n+1), 'capture count')
    limit = end if fault is None else fault
    events = []
    last = -1
    for i, at in enumerate(captures):
        require(last < at <= limit, 'capture order')
        ack = None
        if i < n:
            r = rows[i]
            ack = int(r['ack'])
            require(int(r['station']) == i+1 and int(r['at']) == at and at <= ack <= end
                    and (fault is None or ack < fault), 'receipt')
            last = ack
        events.append([at, ack])
    return events


def optional(x):
    return None if x in (None, '') else int(x)


def queue_ticks(rows, visits, summary):
    ticks = []
    cut = 0
    for r in rows:
        site = r['site']
        dispatch, epoch, end = (int(r[k]) for k in ('dispatch_ms', 'epoch_ms', 'absolute_end_ms'))
        local = optional(r['fault_ms'])
        fault = optional(r['absolute_fault_ms'])
        require(dispatch == cut <= epoch < end == epoch+int(r['end_ms']), 'clock discontinuity')
        require(fault == (None if local is None else epoch+local), 'fault offset')
        stops = [v for v in visits if v['site'] == site]
        events = station_log(stops, [int(v['at']) for v in stops], local, end-epoch)
        require(len(stops) == int(r['visits']), 'queue receipts')
        done = bool(int(r['complete']) and int(r['qualified']) and len(stops) == 3 and fault is None)
        require(done or (len(ticks) == len(rows)-1 and not int(r['complete'])
                         and fault is not None and epoch <= fault <= end), 'queue result')
        ticks.append(dict(site=site, mode=r['mode'], dispatch=dispatch, epoch=epoch, end=end, fault=fault,
                          acks=[epoch+ack for _, ack in events]))
        cut = end
    require(len(ticks) == summary['maps'] > 0 and summary['confirmed'] == len(visits)
            == sum(len(t['acks']) for t in ticks), 'queue totals')
    require(summary['fault_ms'] == ticks[-1]['fault'] and
            (summary['state'] == 'REVIEW' if summary['fault_ms'] is not None else
             summary['state'] == 'COMPLETED' and not summary['pending'] and not summary['unfinished']), 'queue state')
    require(summary['unfinished'] == list(range(len(ticks[-1]['acks'])+1, 4)), 'unfinished stations')
    return ticks


def queues(root, source):
    series = []
    folders = [('原调度', source/'runclock/正式'), ('并行裁剪', root/'联合核对')]
    if (root/'长队核对').exists():
        folders.append(('延长计时', root/'长队核对'))
    for label, folder in folders:
        result = json.loads((folder/'summary.json').read_text())
        require(result['simulation'] and not result['device'] and not result['authorized'], 'scope')
        stops = folder/'到站.csv'
        ticks = queue_ticks(read(folder/'轨迹.csv'), read(stops) if stops.exists() else [], result)
        series.append(dict(label=label, ticks=ticks, result=result))
    return series


def one_run(folder, r, visits):
    f = folder/r['source']
    require(f.resolve().is_relative_to(folder.resolve()), 'trajectory outside map')
    require(sha(f) == r['trace'], 'trajectory changed')
    end, fault = int(r['end_ms']), optional(r['fault_ms'])
    with np.load(f, allow_pickle=False) as z:
        xy = np.vstack([z['warm'][-1, :2], z['plant'][:, :2]])
        require((len(xy)-1)*20 == end > 0, 'duration')
        route = np.vstack([xy[:-1:25], xy[-1]])
    decisions, = folder.rglob(r['site']+'-contact.json')
    captures = [c['captured'] for c in json.loads(decisions.read_text())['decisions']]
    require(len(visits) == int(r['visits']) and len(captures)-len(visits) == int(r['pending_capture']), 'receipts')
    events = station_log(visits, captures, fault, end)
    done = bool(int(r['qualified']) and int(r['complete']) and len(visits) == 3 and fault is None)
    return dict(mode=r['mode'], events=events, end=end, fault=fault, route=route.round(3).tolist(), done=done,
                reason=r['reason'], home=round(float(r['home_mm']), 2) if r['home_mm'] else None)


def sites(root):
    rooms = {}
    for tag in ('over', 'edge', 'fresh'):
        table = root/('评估'+tag)
        visits = read(table/'到站.csv') if (table/'到站.csv').exists() else []
        for r in read(table/'执行.csv'):
            key = r['site']
            folder = root/('实跑'+tag)/'试验/pauseC/4/ok'/key
            design = json.loads((folder/'单穿/设计.json').read_text())
            geom = design['cases'][design['jobs'][0][0]]['cfg']['maps'][key]
            layout = {k: geom[k] for k in ('size', 'boxes', 'points', 'start', 'label')}
            require(len(layout['points']) == 3 and len(layout['size']) == 2 and len(layout['start']) == 2
                    and all(len(p) == 2 for p in layout['points']) and all(len(p) >= 4 for p in layout['boxes'])
                    and all(isinstance(x, (int, float)) for p in [layout['size'], layout['start'], *layout['points'],
                                                                  *layout['boxes']] for x in p), 'map geometry')
            room = rooms.setdefault(key, dict(geom=layout, runs={}))
            require(layout == room['geom'] and tag not in room['runs'] and r['arm'] == tag, 'different site')
            room['runs'][tag] = one_run(folder, r, [v for v in visits if v['site'] == key])
    require(set(rooms) == {f'V{i}' for i in range(701, 733)} and
            all(len(r['runs']) == 3 for r in rooms.values()), 'coverage')
    return rooms


def performance(root):
    tests = read(root/'处理/整场.csv')
    rows = read(root/'处理/逐对.csv')
    require(len(tests) == 2 and tests[0]['name'] == 'original' and len(rows) == 8074, 'bench coverage')
    for t, field in zip(tests, ('old_slack', 'slack_ns')):
        margins = [int(r[field]) for r in rows]
        require(int(t['pairs']) == len(rows) and int(t['late']) == sum(x < 0 for x in margins) and
                min(margins) == int(t['slack']), 'bench totals')
    pairs = [[int(r[k]) for k in ('seq', 'old_slack', 'slack_ns', 'old_ns', 'latency_ns')] for r in rows]
    return dict(tests=tests, pairs=pairs)


def motion(source):
    def d9(name):
        return [r for r in read(source/name) if r['key'] == 'D9']
    samples = d9('brake/正式/逐帧.csv')
    curves = [[float(r[k]) for k in ('ms', 'real', 'sim')] for r in samples]
    variants = d9('brake/正式/分支.csv')
    for name in ('align0', 'reverse0'):
        branch = [v for v in variants if v['arm'] == name]
        for v, frame, point in zip(branch, samples, curves, strict=True):
            require(v['stamp'] == frame['stamp'], 'time alignment')
            point.append(float(v['angle']))
    cams = d9('yawcam/正式/主窗.csv')
    require(len(curves) == 81 and len(cams) == 2 and {c['camera'] for c in cams} == {'video0', 'video2'}
            and all(c['status'] == 'ok' for c in cams), 'D9 coverage')
    return dict(curves=curves, cams=cams)


def render(root):
    root = Path(root).resolve()
    source = HERE.parent if root == HERE.resolve() else root
    data = dict(sites=sites(root), queues=queues(root, source), bench=performance(root), brake=motion(source))
    return Path(__file__).with_suffix('.html').read_text().replace('%%DATA%%', encode(data))


if __name__ == '__main__':
    _, directory, output = sys.argv
    page = render(directory)
    with Path(output).open('x') as stream:
        stream.write(page)
