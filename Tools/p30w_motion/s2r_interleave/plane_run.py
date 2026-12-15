"""Fresh private models for each cross-session geometry and initial-height hypothesis."""
from pathlib import Path
import json,sys
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco as mj
from s2r_rate.load_run import (MS,STEP,LAG,real,raw,sim,predict,require,sha,replay,score,
                               output,window,verify_model,AXES,held,PROBES)
from s2r_coast.load_contact import points
from s2r_rate.load import better
from .plane import DIAG,RADIUS
from .plane_static import RATE,HERE,inspect,cross,ORIGINS

PIN='230e584eab62f92ad3d3c9d6881580b1eb7b40f23e8396855b70e260e696421d'
MODES=(('base',False),('radius',False),('calf',False),('radius',True),('calf',True))

def check():
    file=RATE/'SHA256SUMS'
    require(sha(file)==PIN and sha(raw.URDF)==raw.SHA,'source mismatch')
    for line in file.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(real.ROOT/p)==h,p)
    return {f.name:sha(f) for f in [HERE/'plan.md',*sorted(Path(__file__).parent.glob('plane*.py'))]}

def adjust(r,mode,reseat,par):
    """Preserve encoder-space q and dq. Optionally preserve the original minimum wheel height."""
    m=r.world.model
    d=r.world.data
    ids=verify_model(m,AXES)
    vi=np.asarray(r.world.qi)
    indices=vi[8:12]
    require((m.qpos0[indices]==0).all() and r.data is d,'reference')
    def gap():
        test=mj.MjData(m)
        test.qpos[:]=d.qpos
        mj.mj_fwdPosition(m,test)
        return 1000*points(m,test,ids)[1][:,2].min()
    old=gap()
    if mode=='radius':
        m.geom_size[ids,0]+=DIAG*par['radius_mm']*.001
        m.geom_aabb[ids,3:5]=m.geom_size[ids,:1]
        m.geom_rbound[ids]=np.linalg.norm(m.geom_size[ids,:2],axis=1)
    elif mode=='calf':
        m.qpos0[indices]=DIAG*par['calf_mrad']*.001
    else:require(mode=='base' and not reseat,'mode')
    if mode!='base':mj.mj_setConst(m,mj.MjData(m))
    offset=(old-gap()) if reseat else 0.
    d.qpos[2]+=offset*.001
    new=gap()
    require(not reseat or abs(new-old)<1e-9,'contact')
    return dict(vertical_mm=offset,minimum_initial_mm=old,minimum_new_mm=new),ids

def integrate(state,u,ids):
    m=state['world'].model
    lut=np.full(m.ngeom,4)
    lut[ids]=np.arange(4)
    force=np.zeros((len(u),5))
    f=np.empty(6)
    err=np.empty(len(u))
    def record(i,d):
        for j,c in enumerate(d.contact):
            g,k=c.geom
            if c.efc_address<0 or g!=0:continue
            mj.mj_contactForce(m,d,j,f)
            force[i,lut[k]]+=f[:3]@c.frame.reshape(3,3)[:,2]
        err[i]=d.qfrc_constraint[2]-force[i].sum()
    x,tau=replay(state['world'],state[0],u,record)
    require(np.max(abs(err))<1.e-8 and force.min()>=0,'normal force')
    return x,force,tau

def drive(key,mode,reseat,par,r,a):
    captured=[]
    orig=sim.prior.install
    def setup(runner,*args):
        result=orig(runner,*args)
        # The stock loader validates the untouched URDF after install. Apply the
        # trial condition once at tick zero, after that check and before observation.
        advance=runner.step
        def tick(*step_args):
            require(not captured and not runner.targets,'initial sample')
            info,ids=adjust(runner,mode,reseat,par)
            captured.append((info,ids,runner.world.previous.copy()))
            runner.step=advance
            return advance(*step_args)
        runner.step=tick
        return result
    with patch.object(sim.prior,'install',setup):
        z,state,seed=predict('D1' if key.startswith('D') else key,r,a,{0})
    return z,state,seed,captured

def branch(job):
    key,par=job
    require(par['train']!=key[0] and par['side']==1.,'cross-session geometry')
    data=window(key)
    r,a,grid,_,_,_,_,measured,meta=data
    old=real.load_rows(RATE/'正式/试验.csv')
    ref=next(q for q in old if q['clip']==key and q['offset_mm']=='0' and q['mode']=='measured')
    prior=next(q for q in old if q['clip']==key and q['offset_mm']=='0' and q['mode']=='policy')
    trials,stats,axes,blocks=[],[],[],[]
    for mode,reseat in MODES:
        z,state,seed,captured=drive(key,mode,reseat,par,r,a)
        (info,ids,past),=captured
        policy=held(np.r_[z['tick'][0]-10*MS,z['tick']],np.concatenate([past[None],z['mit']]),grid,LAG)
        if mode=='base':
            origin=z['history'][0].copy()
            meta.update(initial_sha=real.fingerprint(origin),seed_ns=seed)
        start=origin.copy()
        start[2]+=info['vertical_mm']*.001
        require(seed<grid[0],'future sample')
        for label,u in [('measured',measured),('policy',policy)]:
            x,force,tau=integrate(state,u,ids)
            np.testing.assert_array_equal(x[0],start)
            if label=='policy':np.testing.assert_array_equal(x,z['history'])
            tag=dict(clip=key,train=par['train'],mode=label,change=mode,reseat=int(reseat))
            rows,detail,when,other,bins=score(tag,data,x,force)
            trial=dict(**tag,**info,steps=len(x),first15_ms=when,other_ms=other,
                state_sha=real.fingerprint(x),force_sha=real.fingerprint(force),
                torque_sha=real.fingerprint(tau),control_sha=real.fingerprint(u))
            if mode=='base':
                expected=ref if label=='measured' else prior
                for k in ('state_sha','control_sha','force_sha','torque_sha'):
                    require(expected[k]==trial[k],k)
            if label=='measured':require(trial['control_sha']==ref['control_sha'],'MIT changed')
            trials.append(trial)
            stats+=rows
            axes+=detail
            blocks+=bins
            print(key,label,mode,reseat,when,flush=True)
    return trials,stats,axes,blocks,meta

def freeze(dest):
    src=check()
    w,raws,original=inspect()
    locks,compared=cross(w,raws)
    dest.mkdir()
    for name,rows in [('原高差',original),('窗口',[r for r,q in raws]),('标定',locks),('跨场',compared)]:
        output(dest,name,rows)
    return src,locks,compared,original

def run(dest):
    require(not dest.exists(),'new directory required')
    src,locks,compared,original=freeze(dest)
    jobs=[(key,next(v for v in locks if v['train']!=key[0] and v['side']==1.)) for key in PROBES]
    with ProcessPoolExecutor(3) as pool:
        result=list(pool.map(branch,jobs))
    runs,stats,axes,blocks=([row for batch in result for row in batch[i]] for i in range(4))
    baseline={(r['clip'],r['mode'],r['ms']):r for r in stats if r['change']=='base'}
    for r in stats:r['better']=better(baseline[r['clip'],r['mode'],r['ms']],r)
    require(len(runs)==30 and len(stats)==120 and len(axes)==1920 and len(blocks)==1200,'coverage')
    for name,rows in [('试验',runs),('分窗',stats),('逐轴',axes),('百毫秒',blocks)]:output(dest,name,rows)
    from .plane_static import anchors
    from .plane_long import panel
    pairs=anchors(locks,compared)
    continuous,details=panel(locks)
    output(dest,"锚点",pairs)
    output(dest,"连续",continuous)
    output(dest,"连续逐轴",details)
    meta=dict(urdf=raw.SHA,device=raw.DEVICE,prior_sha=PIN,mujoco=mj.__version__,numpy=np.__version__,
        src=src,clips=[v[4] for v in result],step_ns=STEP,lag_ns=LAG.tolist(),windows=ORIGINS,independent=False,device_control=False)
    (dest/'来源.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    from .plane_report import report
    report(dest,locks,compared,original,runs,stats,pairs,continuous)

if __name__=='__main__':run(Path(sys.argv[1]))
