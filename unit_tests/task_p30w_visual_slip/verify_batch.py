"""Audit frozen inputs, physical headings, commanded actions and sensor provenance for every formal run."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tools/p30_route_sim'))
import rig_drive


def audit(root):
    manifest=json.loads((root/'冻结配置.json').read_text())
    tests=manifest['formal_pairs']
    assert len(tests)==30 and len({(r['scenario'],r['trial']) for r in tests})==30
    dig=lambda p:sha256(p.read_bytes()).hexdigest()
    assert manifest['source_sha256']==dig(ROOT/'Tools/p30_route_sim/slip_drive.py')
    assert manifest['baseline_sha256']==dig(ROOT/'Tools/p30_route_sim/rig_drive.py')
    assert manifest['vision_sha256']==dig(ROOT/'Tools/p30_route_sim/rig_vision.py')
    road=rig_drive.Route()
    cfg=rig_drive.profile('P30W')
    scope=[]
    for pair in tests:
        for name in ('baseline','comp'):
            p=root/pair['scenario']/f"{pair['trial']:02d}"/name
            m=json.loads((p/'meta.json').read_text())
            for k,v in pair.items():
                assert m[k]==v, (p,k)
            assert m['params']==manifest['parameters'] and m['source_sha256']==manifest['source_sha256']
            assert m['baseline_controller_sha256']==manifest['baseline_sha256'] and m['vision_sha256']==manifest['vision_sha256']
            for f,k in [('trace.csv','trace_sha256'),('visual.jsonl','visual_sha256')]:
                assert dig(p/f)==m[k]
            with (p/'trace.csv').open() as f:
                rows=list(csv.DictReader(f))
            a={k:np.array([float(r[k]) for r in rows]) for k in ('x','y','yaw','t','vx','vy','wz','actual_vx','actual_vy','actual_wz','camera_yaw','course_valid','body_yaw','slip_est_mps','stale_hold','wz_benchmark')}
            assert np.allclose(a['yaw'],a['camera_yaw']) and np.allclose(a['yaw'],a['body_yaw'])
            delta=np.diff(np.column_stack((a['x'],a['y'])),axis=0)
            moving=np.linalg.norm(delta,axis=1)/np.diff(a['t'])>=.05
            assert np.array_equal(np.r_[False,moving],a['course_valid'].astype(bool))
            expected=np.arctan2(delta[moving,1],delta[moving,0])
            logged=np.array([float(r['course_yaw']) for r in rows if r['course_yaw']])
            assert np.max(np.abs(np.arctan2(np.sin(expected-logged),np.cos(expected-logged))))<1e-8
            assert np.allclose(a['vy'],0)
            assert np.max(abs(a['vx']))<=cfg['speed_cap']+1e-8 and np.max(abs(a['wz']))<=1.+1e-8
            # Re-evaluate the original feedback for stratified rows, including pivot and stop.
            sample=np.unique(np.r_[np.arange(0,len(rows),17),len(rows)-1])
            for i in sample:
                row=rows[i]
                ref,phase=road.at(float(row['mission_t']))
                nxt,_=road.at(float(row['mission_t'])+.025)
                ff=(nxt-ref)/.025
                ff[2]=rig_drive.wrap(nxt[2]-ref[2])/.025
                pose=np.array([float(row[k]) for k in ('est_x','est_y','est_yaw')])
                ctrl=rig_drive.feedback(cfg,pose,ref,ff,phase)
                assert abs(ctrl[2]-a['wz_benchmark'][i])<1e-8
                if name=='baseline' or row['stage']=='stop':
                    if a['stale_hold'][i]: ctrl=np.zeros(3)
                    np.testing.assert_allclose(ctrl,[a[k][i] for k in ('vx','vy','wz')],atol=1e-8,rtol=0)
            cruise=np.isin([r['stage'] for r in rows],['outbound','return'])
            valid=(a['actual_vx']>.12)&cruise
            mae=100*np.mean(abs(a['slip_est_mps'][valid]-a['actual_vy'][valid]))
            scope.append(dict(scenario=pair['scenario'],trial=pair['trial'],controller=name,rows=len(rows),
                              verified_heading_intervals=int(sum(moving)),verified_command_samples=len(sample),
                              simulated_lateral_velocity_mae_cmps=float(mae)))
    return scope


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT/'实验/P30W三机侧滑补偿')
    ap.add_argument('--save',type=Path)
    params=ap.parse_args()
    report=audit(params.root)
    if params.save:
        params.save.write_text(json.dumps(report,indent=2)+'\n')
    print('independent checks: ',len(report),'runs,',sum(r['verified_command_samples'] for r in report),'commands;',
          sum(r['verified_heading_intervals'] for r in report),'moving intervals')
