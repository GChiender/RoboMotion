"""Prefix-only rollouts on copies of the same factory model."""
import copy,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_visibility import brake_sim as s, brake_filter as flt
from s2r_visibility.brake_sim import q,b,p,g,e,NEED
from . import rr_core as c
mj=b.mj
GRID=c.modes()
HERE=Path(__file__).resolve().parent
PLAN=HERE.parents[2]/'unit_tests/task_p30w_s2r_reserve/rr/plan.md'

def change(eng,origin,mode):
    m=copy.copy(origin)
    vi=eng.world.vi[-4:]
    NEED((m.dof_armature[vi]==0).all() and (m.dof_damping[vi]==1).all() and
         (m.dof_frictionloss[vi]==0).all() and m.opt.impratio==100. and m.opt.cone==1,'SR9')
    if mode!='base':
        m.dof_armature[vi],m.dof_frictionloss[vi],m.dof_damping[vi],m.opt.impratio=GRID[mode]
        mj.mj_setConst(m,mj.MjData(m))
    eng.world.model=m

def observe(names,fn):
    """Save longitudinal and lateral speed second moments before each Euler step."""
    original=mj.mj_step
    rows=[]
    def step(m,d):
        v=d.qvel.copy()
        original(m,d)
        _,gap,ids=g.contact(m,d,names)
        rec=np.zeros((4,5))
        rec[:,0]=gap
        jp=np.empty((3,m.nv));jr=np.empty_like(jp)
        for n,con in enumerate(d.contact):
            idx=con.geom2;w=ids.index(idx)
            force=np.empty(6)
            mj.mj_contactForce(m,d,n,force)
            pos=d.geom_xpos[idx]
            axle=d.geom_xmat[idx].reshape(3,3)[:,2]
            mj.mj_jac(m,d,jp,jr,pos,m.geom_bodyid[idx])
            a,l=c.slip(axle,jp@v,jr@v,con.pos-pos)
            mj.mj_jac(m,d,jp,None,con.pos,m.geom_bodyid[idx])
            planar=(jp@v)[:2]
            NEED(abs(planar@planar-a*a-l*l)<1.e-8 and force[0]>=0,'contact speed')
            power=-(force[:3]@con.frame.reshape(3,3))[:2]@planar
            rec[w,1:]+=force[0],force[0]*a*a,force[0]*l*l,power
        rows.append(rec)
    with patch.object(mj,'mj_step',step):z,clip=fn()
    z['contact']=np.asarray(rows)
    np.testing.assert_array_equal(z['contact'][:,:,1],z['loads'][:,:,0])
    return z,clip

def run_job(args):
    k,pre,at,order,par,folder,modes,full=args
    eng=p.s.world();orig=eng.world.model
    names=[e.AXES[i]for i in order]
    lag,err,phases,pair,profile,h=s.prefix(pre,at,order)
    data=dict(at=at,order=order,axes=names,par=par,lag=lag,profile=profile,skip=pair,
              prefix_t=h['state_board_ns'][-3:]-at,prefix_x=h['state'][-3:,order[-4:],1])
    def forecast():return flt.candidate(eng,at,order,names,par,h,profile,pair,lag,10.)
    for mode in modes:
        change(eng,orig,mode)
        z,clip=observe(names,forecast) if full else forecast()
        for field in ['dense','commands','loads','H','tape']+(['contact'] if full else []):
            data[mode+'_'+field]=z[field]
        data[mode+'_clip']=clip
    path=folder/(k+'.npz')
    with path.open('xb') as fp:(np.savez_compressed if full else np.savez)(fp,**data)
    print(k,len(modes),'runs',flush=True)
    return dict(case=k,prefix=p.y.digest(*[pre[key] for key in sorted(pre)]),forecast=e.sha(path))

def rollout(o,main,old,folder,cases,modes,full):
    folder.mkdir()
    path=o/'原厂策略闭环/坡度辨识01/冻结.json'
    NEED(e.sha(path)==p.y.gravity_run.FIXED,'gravity')
    par0=np.array(json.loads(path.read_text())['estimate']['full'])
    jobs=[]
    for k,r,j,order,file in q.events(main,old):
        if k not in cases:continue
        at=r['target_board_ns'][j]
        par=par0.copy()
        if k in q.C:par[4:]=par[2:4]
        jobs.append((k,s.history.cut(r,at),at,order,par,folder,modes,full))
    NEED(tuple(v[0]for v in jobs)==cases,'coverage')
    with ProcessPoolExecutor(4)as pool:records=list(pool.map(run_job,jobs))
    e.write(folder/'截断.json',dict(jobs=records,plan=e.sha(PLAN),gravity=e.sha(path),
         code={f.name:e.sha(f)for f in [Path(m.__file__)for m in (s,p,g,p.y.f,b,flt,c)]+[Path(__file__)]}))

if __name__=='__main__':rollout(*map(Path,sys.argv[1:]),q.TRAIN,list(GRID),False)
