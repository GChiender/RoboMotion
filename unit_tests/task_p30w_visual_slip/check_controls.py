"""Independently recompute sampled commands and count correction types in the frozen batch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Tools/p30_route_sim'))
import rig_drive as old


def check(root):
    initial=json.loads((root/'冻结配置.json').read_text())
    steps={}
    cfg=old.profile('P30W')
    route=old.Route()
    for pair in initial['formal_pairs']:
        scenario=pair['scenario']
        for version in ('baseline','comp'):
            folder=root/scenario/f"{pair['trial']:02d}"/version
            m=json.loads((folder/'meta.json').read_text())
            assert {k:m[k] for k in pair}==pair
            assert initial['source_sha256']==m['source_sha256']
            assert m['params']==initial['parameters']
            assert m['observation_frames']==sum(1 for _ in (folder/'visual.jsonl').open())
            assert m['trace_sha256']==hashlib.sha256((folder/'trace.csv').read_bytes()).hexdigest()
            with (folder/'trace.csv').open() as f:
                rows=list(csv.DictReader(f))
            v=np.array([[float(r[k]) for k in ['vx','vy','wz','vx_benchmark','wz_benchmark']] for r in rows])
            stage=np.array([r['stage'] for r in rows])
            changed_v=abs(v[:,0]-v[:,3])>1e-9
            changed_w=abs(v[:,2]-v[:,4])>1e-9
            assert not np.any(abs(v[:,1])>0)
            assert not np.any(changed_v & ~np.isin(stage,['dock','turnaround']))
            assert not np.any(changed_w & ~np.isin(stage,['outbound','return']))
            assert np.max(abs(v[:,0]-v[:,3]))<=initial['parameters']['turn_delta_v_limit_mps']+1e-9
            if version=='baseline':
                assert not np.any(changed_v|changed_w)
            independent=0
            for r in rows[::20]+[rows[-1]]:
                mission=float(r['mission_t'])
                pose=[float(r[k]) for k in ('est_x','est_y','est_yaw')]
                ref,state=route.at(mission)
                assert state==r['stage']
                nxt,_=route.at(mission+.025)
                ff=(nxt-ref)/.025
                ff[2]=old.wrap(nxt[2]-ref[2])/.025
                cmd=old.feedback(cfg,pose,ref,ff,state)
                assert np.allclose(cmd[[0,2]],[float(r['vx_benchmark']),float(r['wz_benchmark'])],atol=1e-9,rtol=0)
                independent+=1
            row=steps.setdefault((scenario,version),dict(runs=0,sampled_baseline_law=0,cruise_yaw_updates=0,
                                                         pivot_roll_updates=0,total_steps=0,all_three_observed_runs=0))
            row['runs']+=1;row['sampled_baseline_law']+=independent
            row['cruise_yaw_updates']+=int(sum(changed_w));row['pivot_roll_updates']+=int(sum(changed_v))
            row['total_steps']+=len(rows)
            row['all_three_observed_runs']+=int(all(m['accepted'][k]>0 for k in ('front','rear','external')))
    return {f'{s}_{v}':r for (s,v),r in steps.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    result=check(args.directory)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
