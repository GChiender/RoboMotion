"""Recompute the last 500 ms of P38 in 0.5 ms steps for the three-axis check."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from s2r_dispatch import fine as f


def main(maps, folder, output):
    f.offline()
    site = f.load(maps)['P38']
    scene = dict(site, id='P38', name=site['label'])
    rows = []
    original = f.mj.mj_step
    def track(m, d):
        original(m, d)
        rates.append(float(np.linalg.norm(d.qvel[3:6])))
    for case in f.load(folder/'results.json'):
        base = folder/case['folder']/case['name']
        f.require(case['site']=='P38' and case['outcome']=='COMPLETED'
                  and f.sha(base/'trace.npz')==case['npz']
                  and f.sha(base/'review.json')==case['decision'], 'source')
        w, probe = f.setup(scene, 'flat', case['model'])
        f.require(w.model.opt.timestep==.0005 and w.period==40, 'settings')
        log = f.load(base/'review.json')
        with np.load(base/'trace.npz') as data:
            z, mit = data['plant'], data['mit']
        for reply in log['replies']:
            idx = reply['index']
            f.require(reply['accepted'], 'receipt')
            _, xy, h, _ = log['tasks'][idx]
            rates = []
            with patch.object(f.mj, 'mj_step', track):
                record = f.segment(w, probe, z, mit, reply['ms'], 25, (*xy,h))
            f.require(len(rates)==1200 and record['matched'] and np.isfinite(rates).all(), 'replay')
            peak = max(rates[-1001:])
            rows.append(dict(model=case['model'],mode=case['mode'],index=idx,peak_xyz=peak,
                             pass_xyz=int(peak<=.05 and record['all_ok']),**record))
    f.require(len({(r['model'],r['mode'],r['index']) for r in rows})==len(rows)==96,'count')
    f.csv_out(output, rows)
    print(len(rows), sum(r['pass_xyz'] for r in rows), max(r['peak_xyz'] for r in rows),
          max(r['max_error'] for r in rows))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
