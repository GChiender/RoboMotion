"""Bind locally installed motion assets and source files by relative key and digest."""
from pathlib import Path
import json,sys
from s2r_rgb.inputs import sha,require,write
from s2r_cycle.rooms import body
from policy_input import HASHES,DEFAULT
from replay_group import model_card,PREV
from patrol30.dispatch import _AGENT
from s2r_traction.rgb_sim import ROOT

def bind(lab,folder,mode):
    sr=body.SOURCE
    card=model_card(sr)
    urdf=lab/'P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf'
    require(card['urdf_sha256']==sha(urdf),'urdf')
    files=[urdf,sr/PREV/'index.json',sr/PREV/'frozen.json',lab/'P30W双RGB_20261211/motion/结果.md',
         lab/'P30W_动作整理/手动双向三圈_20261212T100859Z/采集说明.md']
    for parent in ['支撑与响应复验','支撑与响应复验/补充']:
        files.extend([sr/parent/'fixed.json',sr/parent/'index.json'])
    for name,digest in HASHES.items():
        p=DEFAULT/name
        require(sha(p)==digest,'policy')
        files.append(p)
    top=ROOT/'unit_tests/task_p30w_sim_real'
    work=[top/p for p in ['interactive/policy_input.py','interactive/policy_live.py','interactive/view_p30w.py',
                     'intake/replay_group.py','policy/turn_driver.py','contact/geometry.py']]
    records=json.loads((folder/'report.json').read_bytes())
    plan=json.loads((folder/'plan.json').read_bytes())
    work.extend([ROOT/k for k in records['code']])
    work.extend([ROOT/k for k in plan['code']])
    work.extend([ROOT/'Tools/p30w_motion/patrol30'/(name+'.py') for name in ('extra','scenes','route')])
    obj=dict(worktree={str(p.relative_to(ROOT)):sha(p) for p in work},
             lab={str(p.relative_to(lab)):sha(p) for p in files},
             agent={k:sha(_AGENT/k) for k in plan['agent']},
             robot='P30W-C0-HW0D3',profile=card['profiles']['ref_j']['fingerprint'],
             step_ns=card['step_ns'])
    require(obj['agent']==plan['agent'] and all(obj['worktree'][k]==v
        for k,v in {**plan['code'],**records['code']}.items()),'source mismatch')
    if mode=='build':write(folder/'bindings.json',obj)
    require(json.loads((folder/'bindings.json').read_bytes())==obj,'changed assets')
    print('bindings verified',len(obj['worktree']),len(obj['lab']),len(obj['agent']),obj['step_ns'])


if __name__=='__main__':bind(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
