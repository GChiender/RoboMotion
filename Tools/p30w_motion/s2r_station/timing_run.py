"""Offline historical audit for one robot, no authority to deploy."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from .timing_audit import hand, gaps, frame_counts, episodes
from .timing_source import read_c, read_d, check, MS
from .timing_math import mix


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(out):
    pins, summary = {}, {}
    docs = {k:[] for k in ('片段','脉冲','切换','手柄','响应','影像','缺口')}
    for name,streams,cameras,meta in [*read_c(pins), read_d(pins)]:
        check(streams)
        pad = {}
        if name == 'D':
            pad,summary['pad'] = hand(streams)
            docs['手柄'].extend(pad.values())
        issues = list(gaps(name,streams))
        docs['缺口'].extend(issues)
        docs['影像'].extend(frame_counts(name,streams,cameras))
        events, modes, feedback = episodes(name,streams,pad)
        docs['脉冲'].extend(events)
        docs['切换'].extend(modes)
        docs['响应'].extend(feedback)
        t,h,u = streams['cmd']
        r = dict(clip=name, status=meta['status'], original_issues=json.dumps(meta['issues'],sort_keys=True),
                 host_length_ms=(meta['end_ns']-meta['start_ns'])/MS if name!='D' else '',
                 pulses=len(events), paired=sum(e['pairing']=='paired' for e in events),
                 board_gaps=sum(g['board_gap'] for g in issues), host_gaps=sum(g['host_gap'] for g in issues),
                 xy_packets=mix(u), pad='raw' if pad else 'unavailable')
        for key,(st,_,_) in streams.items():
            r[key+'_count'] = len(st)
            if name != 'D' and key != 'cmd':
                r[key+'_unmatched'] = meta['unmatched'].get(key,0)
        if len(t):
            for k,label in enumerate(('x','y','yaw')):
                r[label+'_nonzero'] = int(np.count_nonzero(u[:,k]))
                r[label+'_min'] = u[:,k].min()
                r[label+'_max'] = u[:,k].max()
            same = (u[:,0]!=0)&(u[:,1]!=0)
            r['xy_peak_x'] = abs(u[same,0]).max() if same.any() else 0.
            r['xy_hold_ms'] = np.diff(t)[same[:-1]].sum()/MS
        docs['片段'].append(r)
    for key,rows in docs.items():
        table(out/(key+'.csv'),rows)
    summary.update(device='P30W-C0-HW0D3', offline=True, blind=False, robot_access=False,
                   n={k:len(v) for k,v in docs.items()}, source_sha256=pins)
    (out/'摘要.json').write_text(json.dumps(summary,ensure_ascii=False,default=plain,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
