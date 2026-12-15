"""Decode only the prior C / D catalog and compare votes on identical source frames."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np
from s2r_reserve import cam_source as src
from s2r_scenecam.edge_eval import diagnose
from . import real_eval as ev


def read_one(row):
    session, cam, part = row['event'][0], row['camera'], int(row['segment'])
    path = src.SESSIONS[session] / '同步影像' / cam / f'{part:07d}.mjpg'
    meta = src.segment(session, cam, part)[int(row['idx'])]
    if (path.resolve() != path or int(row['seq']) != meta['sequence']
            or int(row['board_ns']) != meta['board_unix_ns'] or meta['epoch'] != 1):
        raise ValueError('source time or sequence mismatch')
    with path.open('rb') as f:
        f.seek(meta['offset_bytes'])
        encoded = f.read(meta['length_bytes'])
    if hashlib.sha256(encoded).hexdigest() != row['sha256']:
        raise ValueError('JPEG mismatch')
    return ev.reduce_bgr(cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR))


def coverage(rows):
    seq = np.array([r['seq'] for r in rows], dtype=np.int64)
    stamp = np.array([r['board_ns'] for r in rows], dtype=np.int64)
    dt = np.diff(stamp) / 1e6
    if (len({(r['event'], r['camera']) for r in rows}) != 1
            or len(rows) < 2 or np.any(dt <= 0) or np.any(np.diff(seq) <= 0)):
        raise ValueError('bad coverage')
    return dict(event=rows[0]['event'], camera=rows[0]['camera'], n=len(rows),
                first_seq=seq[0], last_seq=seq[-1], first_ns=stamp[0], last_ns=stamp[-1],
                span_ms=(stamp[-1]-stamp[0])/1e6, missing=seq[-1]-seq[0]+1-len(rows),
                min_ms=dt.min(), median_ms=np.median(dt), max_ms=dt.max(),
                large_gaps=int((dt > 150).sum()))


def score(row):
    rgb = read_one(row)
    base = dict(event=row['event'], camera=row['camera'], segment=row['segment'], idx=row['idx'],
                seq=int(row['seq']), board_ns=int(row['board_ns']), sha256=row['sha256'], **ev.inspect(rgb))
    cases = {(kind, side): diagnose(ev.alter(rgb, kind, side)) for kind, side in ev.ARMS}
    for (kind, side), outcome in cases.items():
        base[kind+'_'+side] = outcome['vote']
    return base, cases


def stats(rows):
    z = dict(n=len(rows))
    for reason in ['clear', 'alarm', 'raw2', 'quick', 'six']:
        z[reason] = sum(r['reason'] == reason for r in rows)
    z['vote2'] = sum(r['vote'] == 2 for r in rows)
    z['offline2'] = sum(r['offline'] == 2 for r in rows)
    for col in ['same', 'full', 'six']:
        counts = [max(r[col+'_l'], r[col+'_r']) for r in rows]
        z[col+'_ge10'] = sum(c >= 10 for c in counts)
        z[col+'_max'] = max(counts)
    for col in ['red', 'r45', 'dark', 'y50', 'texture', 'texture_l', 'texture_r']:
        values = [r[col] for r in rows]
        for pct, value in zip([0, 5, 50, 95, 100], np.percentile(values, [0, 5, 50, 95, 100])):
            z[f'{col}_p{pct}'] = round(value, 5)
    return z


def emit(dest, name, rows):
    with (dest / name).open('x', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(dest):
    path = src.OLD / '原帧.csv'
    if src.sha(path) != src.SOURCES[path.name]:
        raise ValueError('source catalog changed')
    rows = src.load(path)
    if len({(r['event'][0], r['camera'], r['seq']) for r in rows}) != len(rows) or len(rows) != 1433:
        raise ValueError('source count or duplicate')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = list(pool.map(score, rows))
    items = [row for row, _ in jobs]
    periods, summaries, changes = [], [], []
    windows = sorted({r['event'] for r in items})
    for group in windows + ['C', 'all']:
        for cam in [*src.CAMS, 'both']:
            group_jobs = [(r, v) for r, v in jobs if (group == 'all' or r['event'].startswith(group))
                          and (cam == 'both' or r['camera'] == cam)]
            records = [r for r, _ in group_jobs]
            if group in windows and cam in src.CAMS:
                periods.append(coverage(records))
            summaries.append(dict(group=group, camera=cam, **stats(records)))
            if group in ('C', 'D0', 'D1', 'D2', 'all'):
                for arm in ev.ARMS:
                    cells = ev.transitions([(r['vote'], v[arm]) for r, v in group_jobs])
                    changes.append(dict(group=group, camera=cam, kind=arm[0], side=arm[1], **cells))
    signals = ev.runs(items)
    if sum(z['n'] for z in signals) != sum(row['vote'] != 0 for row in items):
        raise ValueError('incomplete run accounting')
    dest.mkdir(exist_ok=False)
    for name, tab in [('原帧.csv', items), ('覆盖.csv', periods), ('实录.csv', summaries),
                      ('持续.csv', signals), ('注入.csv', changes)]:
        emit(dest, name, tab)
        print(name, len(tab))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
