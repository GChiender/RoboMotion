"""Post-hoc fixed extra 1.6s of zero command, retaining all original failures."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import json,sys,math
import numpy as np
from .grade import Probe, ramp, ps, CASES, unseen, require, sha, write

EXTRA={k:v for k,v in CASES.items() if v[0]}
EXTRA.update(up2=(2,False),down2=(-2,False))


def prepare(w,probe):
    actor=w.actor=ps.PatrolModes(w)
    initial=[]
    for _ in range(80):
        _,hit=probe.step(w,[0.,0.,0.])
        require(hit is None and not hasattr(probe,'issue'),'unsafe warm start')
        initial.append(np.r_[w.data.qpos[:7],math.hypot(*w.data.qvel[:2]),abs(w.data.qvel[5])])
    return actor,np.array(initial)


def work(args):
    s,key,folder=args
    degree,band=EXTRA[key]
    w,xml=ramp(s,degree)
    probe=Probe(w,s,degree,band)
    actor,initial=prepare(w,probe)
    sid=s['id']
    if key in CASES:
        with np.load(folder.parent.parent/key/(sid+'.npz')) as f:
            np.testing.assert_array_equal(initial[:,:7],f['warm_pose'])
            np.testing.assert_array_equal(initial[:,7:],f['warm_rates'])
    with patch.object(ps,'install',lambda _:(w,xml)),patch.object(ps,'PatrolModes',lambda _:actor),          patch.object(ps.terrain,'surface',lambda *_:probe.ids),patch.object(ps.terrain,'validate_contact',probe.validate),          patch.object(ps,'integrate',probe.step):
        result=ps.trial(s,folder,0,0)
    with (folder/(sid+'.contact.npz')).open('xb') as f:
        np.savez_compressed(f,load=probe.load,mu=probe.mu,zone_x=probe.x,centers=probe.positions,
                normal=probe.n,origin=probe.origin,elapsed=probe.elapsed,legs=['FL','RL','FR','RR'],initial=initial)
    print(key,sid,result['reason'],result['accepted'],result['actions'],result['sim_s'],flush=True)
    return dict(case=key,id=sid,matched=key in CASES,
                xml_sha256=__import__('hashlib').sha256(xml.encode()).hexdigest(),
                files={p.name:sha(p) for p in folder.glob(sid+'.*')})


def run(root):
    plan=json.loads((root/'plan.json').read_text())
    require(plan['code']['grade.py']==sha(Path(__file__).with_name('grade.py')),'program')
    require(plan['layouts']==unseen() and len(json.loads((root/'runs.json').read_text()))==36,'maps')
    dest=root/'加长预热'
    dest.mkdir()
    for key in EXTRA:(dest/key).mkdir()
    write(dest/'plan.json',dict(inputs=sha(root/'plan.json'),runs=sha(root/'runs.json'),
        code=sha(Path(__file__)),prior=sha(Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recheck/grade/wait_plan.md'),
        cases=EXTRA,workers=8,extra_ms=1600,warmup_ms=3200))
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(work,[(s,k,dest/k) for k in EXTRA for s in unseen()]))
    write(dest/'runs.json',results)


if __name__=='__main__':run(Path(sys.argv[1]))
