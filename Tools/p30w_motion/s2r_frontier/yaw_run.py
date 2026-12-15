"""Offline held-event forecasts. Only strict board-clock prefixes enter the receiving branch."""
import copy
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from s2r_contactfit import settle as s,brake as b
from s2r_horizon.drive import delays
from s2r_margin import gravity_solver as f,gravity_run,gravity as g
from . import yaw_patch as y

ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'unit_tests/task_p30w_s2r_frontier/yaw/plan.md'
GRAVITY='原厂策略闭环/惯性对齐01'
GRAVITY_SHA='333a2ea229d2b85470fad36fba77346fc14d4216665a975d6e8423a7dc55a599'
STUDY=('none','full','wrong','hip','rest')
PRELOAD={k:(k,-.003,.59) for k in STUDY}
for kind in ('none','full'):
    for tag,bias,arm in [('flush',0.,.59),('deep',-.006,.59),('half',-.003,.295),('bare',-.003,0.)]:
        PRELOAD[kind+'_'+tag]=(kind,bias,arm)
sha=s.m.sha


def digest(*values):
    h=hashlib.sha256()
    for v in values:
        h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
    return h.hexdigest()


def prepare(o,raw_file):
    root=o/GRAVITY
    sums=root/'SHA256SUMS'
    s.require(sha(raw_file)==gravity_run.SOURCE and sha(sums)==GRAVITY_SHA,'source')
    table={line.split('  ')[1]:line.split('  ')[0]for line in sums.read_text().splitlines()}
    prefixes={};donors={};calibration=[]
    with np.load(raw_file)as raw:
        tm=raw['target_board_ns'];targets=raw['target'];names=list(raw['joint_names'])
        for e in range(1,5):
            ef=root/f'E{e}.npz';ff=root/f'F{e}.npz'
            s.require(sha(ef)==table[ef.name] and sha(ff)==table[ff.name],'evidence')
            with np.load(ef) as z:
                axis=list(z['axis']);at=int(z['t'][0]);par=z['par']
                h={k[7:]:z[k] for k in z.files if k.startswith('prefix_')}
            order=np.array([names.index(u)for u in axis])
            y.check(h,at)
            expected=b.prefix(raw,at)
            for k in h:np.testing.assert_array_equal(h[k],expected[k])
            j=int(tm.searchsorted(at))
            s.require(tm[j]==at and j in b.triggers(tm,targets),'switch')
            s.require(h['imu'][-1,5]*(1 if e%2 else -1)>.05,'sign')
            prefixes[e]=(h,at,order,axis,par)
            # This intervention bank is for the opposite historical segment only.
            clocks=at+np.arange(5)*20_000_000+4_000_000
            idx=tm.searchsorted(clocks,'right')-1
            s.require(np.max(clocks-tm[idx])<4_000_000 and (tm[idx]>=clocks-4_000_000).all(),'donor')
            with np.load(ff)as archive:
                base=archive['plane_normal_commands'][:5,:12,0]
            donors[e]=targets[idx][:,order[:12],0]-base
            calibration.append(dict(donor=e,at=at,offsets_ns=(tm[idx]-at).tolist(),
                  prefix=digest(*[h[k]for k in sorted(h)]),residual=donors[e].tolist()))
    return prefixes,donors,calibration


def forecast(eng,prefix,delta,bias,arm):
    h,at,order,axis,par=prefix
    y.check(h,at)
    current=copy.copy(eng);w=copy.copy(current.world);current.world=w
    s.require(np.all(w.model.dof_armature[w.vi[:4]]==.59),'hip prior')
    if arm!=.59:
        w.model=copy.copy(w.model)
        w.model.dof_armature[w.vi[:4]]=arm
        b.mj.mj_setConst(w.model,b.mj.MjData(w.model))
    original=b.lift
    def init(*args):
        return original(*args[:-1],bias)
    class Feed(b.Feed):
        cycle=0
        def action(self,*args):
            u=y.correct(super().action(*args),self.cycle,delta)
            self.cycle+=1
            return u
    with patch.object(b,'Feed',Feed),patch.object(b,'lift',init):
        return f.forecast(current,h,at,order,axis,2600,par,'plane_normal')


def run(job):
    event,prefix,bank,where=job
    h=prefix[0]
    eng=s.world()
    eng.delay[:,0]=delays('full')
    output={};summary=[]
    for key,(kind,bias,arm) in PRELOAD.items():
        delta=y.transfer(event,h['imu'][-1,5],bank,kind)
        z,meta,clip=forecast(eng,prefix,delta,bias,arm)
        for k,v in z.items():output[key+'_'+k]=v
        summary.append(dict(event=event,key=key,bias_mm=1000*bias,arm=arm,
            clipped=clip,corrector=digest(delta),states=digest(z['dense'],z['coarse']),
            commands=digest(z['commands'],z['tape']),contact=digest(z['loads'],z['contacts'])))
    with (where/f'Y{event}.npz').open('xb')as stream:np.savez_compressed(stream,**output)
    return summary


def main(o,raw,where):
    where.mkdir()
    prefixes,donors,calibration=prepare(o,raw)
    s.m.write(where/'模板.json',dict(cycles=5,step_ms=20,raw=sha(raw),events=calibration,
        gravity=GRAVITY_SHA,plan=sha(PLAN),code={p.name:sha(p)for p in
        [Path(m.__file__)for m in [s,b,f,g,y]]+[Path(__file__)]}))
    jobs=[(e,prefixes[e],{j:donors[j]for j in ((3,4)if e<=2 else (1,2))},where)for e in range(1,5)]
    with ProcessPoolExecutor(4)as pool:rows=sum(pool.map(run,jobs),[])
    s.csv_out(where/'仿真.csv',rows)
    print(len(rows),'forecasts')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
