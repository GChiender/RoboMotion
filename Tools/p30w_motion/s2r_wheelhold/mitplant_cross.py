"""Locked physical-parameter intervention under identical MIT targets."""
import copy
from dataclasses import asdict
import json
from types import SimpleNamespace
from pathlib import Path
import mujoco as mj
import numpy as np
from s2r_station.lateral_math import held,compare
from .mitplant_math import event,MS,order
from .mitplant_run import replay,require,sha,HERE,src,fingerprint,STEP,real
from . import parameters,roll

PIN='ae7b8c811e97e92c587c80d2fcade60ca2dbdf6c8e8d3d18cd821ab7dd1ae6ea'
MODEL='loss075_firm'


def dry_ok(dry,limit):
    return (dry.ndim==2 and dry.shape[1]==4 and len(dry)>0 and np.isfinite(dry).all()
            and (np.max(np.abs(dry),axis=0)>0).all() and np.max(np.abs(dry))<=limit+1e-9)


def lock(digest):
    p=HERE.parent/'main/校验/冻结.json'
    require(sha(p)==PIN,'selection changed')
    frozen=json.loads(p.read_text())
    require(frozen['selected']==MODEL and frozen['urdf']==src.SHA and frozen['source']==digest,'lock identity')
    require(asdict(parameters.GRID[MODEL]) in frozen['grid'],'grid')
    for mod in (parameters,roll):
        f=Path(mod.__file__)
        require(frozen['inputs'][f.name]==sha(f),'clocked implementation')


def alternate(state,a):
    w=state['world']
    new=SimpleNamespace(model=copy.copy(w.model),qi=w.qi,vi=w.vi,ai=w.ai,limit=w.limit)
    cfg=parameters.GRID[MODEL]
    ids=roll.tune(SimpleNamespace(world=new),{'names':a['names']},cfg)
    d=copy.copy(state['start'])
    d.qacc_warmstart[:]=0.
    mj.mj_forward(new.model,d)
    require(np.all(new.model.dof_frictionloss[ids]==.75) and
        np.all(w.model.dof_frictionloss[ids]==0),'candidate isolation')
    for key in ('qpos','qvel','time'):
        np.testing.assert_array_equal(getattr(d,key),getattr(state['start'],key))
    return new,d,ids


def controlled(alt,tape):
    w,d,ids=alt
    values=np.empty((len(tape),4))
    kind=int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF)
    terms=np.flatnonzero(d.efc_type[:d.ne+d.nf]==kind)
    mapping=d.efc_id[terms].tolist()
    slots=terms[[mapping.index(j) for j in ids]]
    def capture(i,live):
        require(np.all(live.efc_id[slots]==ids) and np.all(live.efc_type[slots]==kind),'friction ids')
        values[i]=live.efc_force[slots]
    z,tau=replay(w,d,tape,capture)
    require(dry_ok(values,.75),'friction bound')
    return z,tau,values


def compare_group(meta,a,r,on,t,base,alt,dry,rows):
    jt=r['send_ns']
    lo,hi=on-60*MS,on+300*MS
    sel=(jt>=lo)&(jt<hi)
    clock=jt[sel]
    measured=r['dq'][sel][:,order(r['joint_names'],a['names'])[12:]]
    origin,locked=[held(t,x[:,38:],clock,STEP) for x in (base,alt)]
    first=clock>=on
    require(len(clock[first])>120 and max(np.diff(clock))<=4*MS,'support')
    for j,label in enumerate([*a['names'][12:],'wheels']):
        z=slice(j,j+1) if j<4 else slice(None)
        obs,old,new=[v[:,z] for v in (measured,origin,locked)]
        peak=np.max(abs(dry[(t>=on)&(t<hi),z]))
        for level in (.05,.1,.2):
            real_edge,*sim_edges=[event(clock,abs(v).max(1),on,hi,4,level) for v in (obs,old,new)]
            row=dict(**meta,channel=label,level=level,frames=first.sum(),peak_friction=peak,
                     zero_rmse=real.rms(obs[first]),above_fraction=float((abs(obs[first])>level).mean()),
                     real_ms=real_edge.get('hi_ms'),real_status=real_edge['status'])
            for key,m,v in zip(('base','alt'),sim_edges,(old,new),strict=True):
                left,right,delta,status=compare(real_edge,m)
                row.update({key+'_ms':m.get('hi_ms'),key+'_status':m['status'],key+'_screen':status,
                    key+'_error_ms':delta,key+'_lo_ms':left,key+'_hi_ms':right,
                    key+'_rmse':real.rms(v[first]-obs[first]),key+'_peak':np.max(abs(v[first]))})
            for stem in ('real','base','alt'):
                key=stem+'_ms'
                row[stem+'_first_axis']=''
                if j==4:
                    firsts=[(a['channel'][:2],a[key]) for a in rows if a['clip']==meta['clip']
                           and a['arm']==meta['arm'] and a['level']==level]
                    require(len(firsts)==4,'wheel set')
                    row[stem+'_first_axis']=lead(row[key],firsts)
            rows.append(row)


def lead(event_ms,items):
    if event_ms is None:return ''
    return '+'.join(axis for axis,t in items if t==event_ms) or 'mixed'
