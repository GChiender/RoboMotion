"""Verify every command against its recorded estimated pose, keeping truth in a separate comparator."""
from pathlib import Path
import json
import sys

import numpy as np
from s2r_rgb.unseen import unseen
from s2r_rgb import variant
from s2r_rgb.inputs import require, sha, write
from patrol30 import coupled


def calc(p, task, start):
    _, goal, h, _ = task
    control = coupled.approach(p,goal,h,True)
    if any(control):
        control = variant.adjust('center',p,goal,h,start,control)
    return control


def check(folder, sid, s):
    doc = json.loads((folder/(sid+'.json')).read_text())
    tasks = doc['tasks']
    with np.load(folder/(sid+'.npz')) as f:
        est,plant,home,req,cmd = [f[k] for k in ('estimate','plant','warm_pose','requested','command')]
    truth = np.vstack((home[-1],plant[:,:7]))
    trip = doc['result']['trip_ms']
    phase = idx = observable = delta = 0
    expected = np.zeros_like(req)
    for i in range(len(req)):
        e = doc['events'][i//10]
        if e['index'] != idx:
            idx, phase = e['index'], 0
        task = tasks[e['requested']]
        enabled = e['permit'] and not task[3] and phase==0 and (trip is None or 20*i<trip)
        if enabled:
            start = tasks[idx-1][1] if idx else s['start']
            expected[i] = calc(est[i],task,start)
            alternative = calc(truth[i],task,start)
            delta += int(np.max(abs(expected[i]-alternative))>1e-9)
            observable += 1
        if not e['permit']:
            phase = 0
        elif not any(expected[i]):
            phase += 20
    np.testing.assert_array_equal(expected,req)
    prev = np.vstack(([0.,0.,0.],cmd[:-1]))
    np.testing.assert_array_equal(prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),cmd)
    return dict(total=len(req), navigated=observable, changed=delta,
                plant_sha256=__import__('hashlib').sha256(plant.tobytes()).hexdigest())


def main(root,out):
    results = {}
    for phase in ('基线与扰动','起点校准'):
        for mode in json.loads((root/phase/'plan.json').read_text())['cases']:
            label = phase+'/'+mode
            rows = {s['id']:check(root/label,s['id'],s) for s in unseen()}
            results[label] = rows
            totals = {k:sum(r[k] for r in rows.values()) for k in ('total','navigated','changed')}
            print(label,totals,flush=True)
            require((totals['changed']==0)==(mode=='zero'),'unexpected command equivalence')
    for s in unseen():
        a,b = [results['起点校准/mix_'+m][s['id']] for m in ('plus','minus')]
        require(a['plant_sha256']==b['plant_sha256'],'corrected physical trajectories differ')
    write(out,results)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
