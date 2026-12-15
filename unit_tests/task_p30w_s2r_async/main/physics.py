"""Replay the new full matrix and the separate P11 extension with original 0.5 ms solver."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,csv
from s2r_dispatch import fine as f
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'task_p30w_s2r_dispatch/spin'))
from baseline import verify
from unittest.mock import patch
import numpy as np


def check(job):
    folder,scene,part=job
    if part=='full' and scene['id']=='P11':
        # Review reached the end of a finite timing series. Check actual earlier receipts.
        result=refused((folder,scene))
    else:result=verify((folder,scene))
    return [dict(part=part,**r) for r in result]


def main(maps,root,dest):
    f.offline()
    data=f.load(maps)
    jobs=[]
    expected=set()
    for part in ('full','tail'):
        for r in f.load(root/part/'results.json'):
            s=r['site']
            jobs.append((root/part/'goal'/r['folder'],dict(data[s],id=s,name=data[s]['label']),part))
        for name in ('到位','恢复'):
            with (root/('核对-'+part)/(name+'.csv')).open(encoding='utf-8-sig') as file:
                for r in csv.DictReader(file):expected.add((part,r['site'],r['model'],int(r['ms'])))
    with ProcessPoolExecutor(12) as pool:
        rows=[r for records in pool.map(check,jobs) for r in records]
    f.require(len(rows)==len(expected) and expected=={(r['part'],r['site'],r['model'],r['ms']) for r in rows},'scope')
    f.csv_out(dest,rows)
    for part in ('full','tail'):
        for receipt in (True,False):
            data=[r for r in rows if r['part']==part and (r['index']>=0)==receipt]
            print(part,receipt,len(data),sum(r['pass_xyz'] for r in data),sum(r['points'] for r in data),
                  max(r['peak_xyz'] for r in data),max(r['max_error'] for r in data))
def refused(job):
    folder, scene = job
    case = f.load(folder/'case.json')
    base = folder/case['name']
    f.require(case['mode']=='hybrid' and case['outcome']=='REVIEW' and case['end']=='trace_end'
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
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
