"""Offline fixed-crossing runs. Only the four zero-reference wheel gains are varied."""
from concurrent.futures import ProcessPoolExecutor
from math import sin,radians
from pathlib import Path
from unittest.mock import patch
import json,sys
import numpy as np
from s2r_recheck import grade_cross as gc
from s2r_recheck.grade_wait import prepare
from s2r_recheck.grade_cross_check import same
from s2r_rgb.inputs import require,write,sha

KD=(5,6,8,10,12)
GND=gc.PRIOR
CROSS='2c77fefc69fb55d885a909e512bd98d91ebb41c808265c299e5b03a877d592ea'
ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'unit_tests/task_p30w_s2r_contact/grade/plan.md'


def terminal(angle,kd):
    """Magnitude along increasing downhill slope, mm/s. Straight rolling approximation."""
    return 1000.*57.2697625*9.81*sin(radians(angle))*.108**2/(4*(1.+kd))


class Hold:
    def __init__(self,kd):
        require(type(kd) is int and kd in KD,'gain outside experiment')
        self.kd=kd
        self.armed=False

    def apply(self,command,target):
        require(np.shape(command)==(3,) and np.isfinite(command).all() and
                target.shape==(16,6) and np.isfinite(target).all(),'bad control')
        if max(abs(float(u)) for u in command)>1e-10:
            self.armed=True
            return target
        if not self.armed:return target
        require(np.all(target[-4:]==[0.,0.,0.,0.,5.,60.]),'not a factory hold')
        changed=target.copy()
        changed[-4:,4]=self.kd
        return changed


def rank(row):
    return row['passes'],-row['rebound'],row['accepted'],-row['worst_stop_ms'],-row['kd']


def select(stats):
    return max(stats,key=rank)['kd']


def manifest(folder,digest):
    require(sha(folder/'SHA256SUMS')==digest,'manifest')
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        val,rel=line.split('  ',1)
        require(sha(folder/rel)==val,'reference changed')


def mark(folder,sid):
    doc=json.loads((folder/(sid+'.json')).read_text())
    trigger=doc['result']['trigger_ms']
    with np.load(folder/(sid+'.npz')) as z:
        frame=z['plant'][trigger//20-1]
    require(trigger==600 and np.linalg.norm(frame[7:9])>.135,'insufficient reference')
    return dict(at_ms=trigger,xy=frame[:2].tolist(),heading=gc.heading(frame))


def simulate(scene,terrain,cap,kd,folder,reference):
    controller=Hold(kd)
    original=[]
    def initialize(w,probe):
        actor,initial=prepare(w,probe)
        vanilla=actor.step
        def limit(omega,down,q,v,command):
            native=vanilla(omega,down,q,v,command)
            original.append(native.copy())
            return controller.apply(command,native)
        actor.step=limit
        return actor,initial
    with patch.object(gc,'prepare',initialize):
        gc.trial(scene,folder,terrain,cap,reference)
    return np.stack(original[80:])


def summary(doc,plant,reference):
    outcome=doc['result']
    events=doc['events']
    t=reference['at_ms']
    i=t//20
    onset=plant[i-1]
    target=doc['tasks'][events[t//200]['requested']]
    exposed=gc.gate(np.linalg.norm(onset[7:9]),np.linalg.norm(onset[:2]-target[1]),target[3])
    require(t==outcome['trigger_ms'] and not events[t//200]['requested'],'first segment')
    require([e['ms'] for e in events if e['truth']]==list(range(t,t+2200,200)),'crossing')
    stop=outcome['stop_ms']
    peak=int(any(e['ms']>t+stop and not e['permit'] and not e['stop'] and e['ms']<=t+4200 for e in events)) if stop else 1
    return dict(admissible=int(exposed),passes=int(exposed and outcome['estimated_pass']),
                reason=outcome['reason'],stop_ms=stop,accepted=outcome['accepted'],rebound=peak,
                clearance=outcome['min_person_gap_m'],complete=outcome['complete'])


def reference_dir(old,cross,terrain,cap):
    return old/'加长预热'/terrain if cap==200 else cross/(f'v{cap}_'+terrain)


def worker(job):
    scene,terrain,cap,kd,stage,old,cross,marking=job
    sid=scene['id']
    label=f'k{kd:02d}_v{cap}_{terrain}'
    folder=stage/label
    original=simulate(scene,terrain,cap,kd,folder,marking)
    path=folder/sid
    baseline=reference_dir(old,cross,terrain,cap)/sid
    if kd==5:same(baseline,path,True)
    doc=json.loads(path.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz')) as z,np.load(baseline.with_suffix('.npz')) as before:
        q=z['plant']
        report=summary(doc,q,marking)
        i=marking['at_ms']//20
        np.testing.assert_array_equal(z['warm_pose'],before['warm_pose'])
        for key in ('plant','command','mit'):
            np.testing.assert_array_equal(z[key][:i],before[key][:i])
        native=original.copy()
        cmd=z['command']
        walk=np.max(np.abs(cmd),axis=1)>1e-10
        mask=np.maximum.accumulate(walk)&~walk
        require(len(q)==len(original),'history length')
        require(np.all(native[mask,-4:]==[0.,0.,0.,0.,5.,60.]),'wheel defaults')
        native[mask,-4:,4]=kd
        np.testing.assert_array_equal(native,z['mit'])
        require(z['requested'][:,0].max()<=cap/1e3+1e-10,'speed not frozen')
    if cap==200:require(report['admissible'],'primary trial lost excitation')
    with path.with_suffix('.control.npz').open('xb') as f:
        np.savez_compressed(f,native=original,hold=mask)
    print(stage.name,sid,label,report['reason'],report['passes'],report['stop_ms'],report['accepted'],flush=True)
    return dict(case=label,id=sid,terrain=terrain,kd=kd,cap=cap,mark=marking,stage=stage.name,
        files={p.name:sha(p) for p in folder.glob(sid+'.*')},**report)


def aggregate(entries):
    stats=[]
    for kd in KD:
        selected=[v for v in entries if v['kd']==kd]
        require(len(selected)==8 and sum(v['admissible'] for v in selected)==8,'training set')
        stats.append(dict(kd=kd,worst_stop_ms=max(v['stop_ms'] or 900000 for v in selected),
                     **{k:sum(v[k] for v in selected) for k in ('passes','rebound','accepted','complete')}))
    return stats


def schedule(src):
    old,cross=src/'地形复核01',src/'同刻横穿01'
    manifest(old,GND);manifest(cross,CROSS)
    frozen=src/'坡面调速01/frozen.json'
    require(sha(frozen)==gc.FROZEN,'speed selection')
    modes=json.loads(frozen.read_text())['best']
    caps={k:modes['up' if k.startswith('up') else 'down']['speed'] for k in gc.TERRAINS}
    layouts=gc.unseen()
    marks={}
    for terrain in (*gc.TERRAINS,'up','down'):
        for s in layouts:
            if terrain in ('up','down') and s in layouts[:2]:continue
            key=terrain+'_'+s['id']
            marks[key]=mark(old/'加长预热'/terrain,s['id'])
    return old,cross,caps,marks,layouts


def run(src,out):
    old,cross,caps,marks,layouts=schedule(src)
    out.mkdir()
    codefiles=[Path(__file__),PLAN,*[Path(gc.__file__).with_name(name) for name in
              ('grade.py','grade_wait.py','grade_cross.py','grade_check.py','grade_cross_check.py','grade_brake.py')]]
    write(out/'plan.json',dict(terrain=GND,cross=CROSS,speed=gc.FROZEN,grid=KD,workers=8,
        scripts={p.relative_to(ROOT).as_posix():sha(p) for p in codefiles},fixed=marks,caps=caps,
        train=[s['id'] for s in layouts[:2]],check=[s['id'] for s in layouts[2:]],
        selection='strict passes, fewer returns to motion in hold, accepted attempts, shorter worst stop, lower kd'))
    def tasks(stage,scenes,settings):
        folder=out/stage
        folder.mkdir()
        for terrain,cap,kd in settings:
            (folder/f'k{kd:02d}_v{cap}_{terrain}').mkdir()
        return [(s,terrain,cap,kd,folder,old,cross,marks[terrain+'_'+s['id']])
               for terrain,cap,kd in settings for s in scenes]
    with ProcessPoolExecutor(max_workers=8) as pool:
        fit=list(pool.map(worker,tasks('fit',layouts[:2],[(k,200,v) for v in KD for k in gc.TERRAINS])))
        stats=aggregate(fit)
        selected=select(stats)
        frozen=out/'frozen.json'
        write(frozen,dict(plan=sha(out/'plan.json'),fit=fit,stats=stats,selected=selected))
        digest=sha(frozen)
        print('FROZEN',digest,selected,stats,flush=True)
        # Retain the control even if it won. No lookup of trial scores for model selection after this point.
        active=list(dict.fromkeys([5,selected]))
        check=list(pool.map(worker,tasks('check',layouts[2:],[(k,200,v) for v in active for k in gc.TERRAINS])))
        write(out/'check.json',dict(frozen=digest,trials=check))
        more=list(pool.map(worker,tasks('slow',layouts[2:],[(k,caps[k],v) for v in active for k in gc.TERRAINS])+
                  tasks('mild',layouts[2:],[(k,200,v) for v in active for k in ('up','down')])))
        require(sha(frozen)==digest,'fit changed')
        write(out/'extra.json',dict(frozen=digest,trials=more))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
