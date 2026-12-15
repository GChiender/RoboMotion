"""Check 3-axis norm at physics rate on distinct baseline receipts and resumes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import csv, sys
import numpy as np
from s2r_dispatch import fine as f


def verify(job):
    folder, scene = job
    case = f.load(folder/'case.json')
    base = folder/case['name']
    f.require(case['mode']=='hybrid' and case['outcome']=='COMPLETED'
              and f.sha(base/'trace.npz')==case['npz']
              and f.sha(base/'review.json')==case['decision'], 'source')
    w, probe = f.setup(scene, 'flat', case['model'])
    f.require(w.model.opt.timestep==.0005 and w.period==40, 'settings')
    log = f.load(base/'review.json')
    with np.load(base/'trace.npz') as data:
        z, mit = data['plant'], data['mit']
    rows = []
    original = f.mj.mj_step
    def track(m,d):
        original(m,d)
        rates.append(d.qvel[3:6].copy())
    events = [(r['ms'], r['index']) for r in log['replies'] if r['accepted']]
    events.extend((t,-1) for _,t,_ in log['restarts'])
    for t, idx in sorted(events):
        goal, width = None, 125
        if idx>=0:
            _, xy, h, _ = log['tasks'][idx]
            goal, width = (*xy,h), 25
        rates = []
        with patch.object(f.mj,'mj_step',track):
            rec = f.segment(w,probe,z,mit,t,width,goal)
        f.require(len(rates)==(width+5)*40 and rec['matched'] and rec['all_ok'], 'replay')
        values = np.linalg.norm(np.array(rates)[-rec['points']:], axis=1)
        f.require(np.isfinite(values).all(), 'non-finite')
        peak = float(max(values))
        rows.append(dict(site=case['site'],model=case['model'],index=idx,ms=t,
                         points=rec['points'],peak_xyz=peak,sample_xyz=float(max(values[::40])),
                         peak_ms=t+(int(np.argmax(values))+1-len(values))*.5,
                         pass_xyz=int(peak<=.05),max_error=rec['max_error'],trace=case['npz']))
    return rows


def main(root, output):
    f.offline()
    maps=f.load(root/'地图.json')
    jobs=[]
    for r in f.load(root/'full/results.json'):
        if r['mode']!='hybrid':continue
        m=maps[r['site']]
        jobs.append((root/'full'/r['folder'],dict(m,id=r['site'],name=m['label'])))
    f.require(len(jobs)==120, 'jobs')
    with ProcessPoolExecutor(12) as pool:
        rows=[r for result in pool.map(verify,jobs) for r in result]
    with (root/'fine/全部.csv').open(encoding='utf-8-sig') as data:
        original={(r['trace'],int(r['ms']),int(r['index'])) for r in csv.DictReader(data)}
    f.require(len(rows)==len(original)==2816 and
              {(r['trace'],r['ms'],r['index']) for r in rows}==original, 'coverage')
    f.csv_out(output,rows)
    for kind in (True,False):
        sub=[r for r in rows if (r['index']>=0)==kind]
        print('receipt' if kind else 'resume',len(sub),sum(r['pass_xyz'] for r in sub),
              max(r['peak_xyz'] for r in sub),sum(r['points'] for r in sub),
              'hidden',sum(r['sample_xyz']<=.05 and r['peak_xyz']>.05 for r in sub))
        for r in sub:
            if not r['pass_xyz']:print(r)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
