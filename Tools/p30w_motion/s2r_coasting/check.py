"""Recompute each physical decision, actuator input, boundary and score from recorded clocks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from . import trial,batch,blend,taper
from .trial import HERE,OLD,DEV,TEST,study,sim,proof,load,sha,read,write,require,save,CLEAR
from s2r_sweep.audit import score
from s2r_precision.measure import holds
import numpy as np,sys

def transition(leg,cap,mode):
    n={'short':3,'even':6,'long':12}[mode]
    y=leg.copy()
    for a,b in np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2):
        if a<1 or abs(leg[a,:4]-leg[a-1,:4]).max()<.20:continue
        j=min(a+n-1,b)
        u=(np.arange(j-a)+1)[:,None]/n
        y[a:j]=(1-u)*leg[a-1]+u*leg[a:j]
    return y

def ramp(mode,obs,doc,policy):
    pose=obs[:,2:5]
    tasks=doc['tasks']
    indices=obs[:,1].astype(int)
    starts=np.array([[1.8,5.6]]+[r[1] for r in tasks[:-1]])[indices]
    goals=np.array([r[1] for r in tasks])[indices]
    h=np.array([r[2] for r in tasks])[indices]
    x=policy[:,5:].copy()
    for i in np.flatnonzero((x[:,0]==0)&(x[:,1]==0)&(abs(x[:,2])>.4)):
        x[i]=sim.gc.variant.adjust('center',sim.instant(*pose[i,:2],round(float(pose[i,2]),5)),goals[i],h[i],starts[i],x[i])
    along=np.sum((goals-pose[:,:2])*np.column_stack([np.cos(h),np.sin(h)]),axis=1)
    mask=(along>0)&(along<.18)
    cap=np.interp(along,[.06,.18],[taper.LIMITS[mode],.15])
    changes=mask&(x[:,0]>cap)
    x[changes,0]=cap[changes]
    idx=(starts==[1.8,5.6]).all(1)&(np.linalg.norm(pose[:,:2]-starts,axis=1)<=.400000000001)
    norm=np.linalg.norm(x[:,:2],axis=1)
    idx&=norm>.1
    x[idx,:2]*=.1/norm[idx,None]
    return x,changes

def compare(old,f,mode,kind):
    mix=mode in blend.LENGTH
    nominal=load(old.with_name('review.json'))
    doc=load(f.with_name('review.json'))
    require(all(nominal[k]==doc[k] for k in ('tasks','layout','terrain','model','mode','name','origin','start')),'different plan')
    with np.load(f) as z,np.load(old) as ref:
        cmd=z['command'];req=z['requested'];mit=z['mit'];ob=z['observations']
        field='mit' if mix else 'requested'
        u=z[field];v=ref[field]
        n=min(len(u),len(v))
        changes=np.flatnonzero((u[:n]!=v[:n]).reshape(n,-1).any(1))
        if not len(changes):
            require(sha(f)==sha(old),'unexpected divergence')
            first=-1
        else:
            first=int(changes[0])
            require(mode!='base' and np.array_equal(z['warm'],ref['warm']),'start')
            for key in ('requested','command','mit','torques','observations','plant'):
                j=first+int(key=='observations' or mix and key in ('command','requested'))
                require(np.array_equal(z[key][:j],ref[key][:j]),'before '+key)
            delta=u[first]-v[first]
            if mix:
                require(not delta[12:].any() and not delta[:12,1:].any() and not cmd[first].any(),'initial leg modification')
            else:require(delta[0]<0 and not delta[1:].any(),'only forward')
        require(not req[ob[:,17]==0].any(),'unpermitted')
        prev=np.vstack((np.zeros((1,3)),cmd[:-1]))
        np.testing.assert_allclose(cmd,prev+np.clip(req-prev,[-.02,-.02,-.04],[.02,.02,.04]),atol=1e-12,rtol=0)
        area=next(p for p in f.parents if p.name=='lookout')
        summary,events=proof.check(f,True)
        leg=mit[:,:12,0]
        raw=leg
        raw_hash=''
        activity=np.zeros(len(ob),dtype=bool)
        zero=abs(cmd).max(1)<=1e-10
        if mix:
            path=area/(doc['layout']+'-raw.npz')
            raw_hash=sha(path)
            with np.load(path) as archive:raw=archive['leg'][160:]
            require(leg.shape==raw.shape and np.isfinite(raw).all(),'leg timeline')
            if first>=0:require(np.array_equal(raw[first],v[first,:12,0]),'first target')
            with np.load(f.parent.parent/'monitor.npz') as a:cap=a['anchors'][80:,1].astype(bool)
            # A cap that starts after the first zero tick cannot create a new motion transition.
            eligible=np.zeros(len(ob),dtype=bool)
            for a,b in np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape(-1,2):
                if a>0 and cap[a]:eligible[a:b]=True
            wanted=transition(raw,eligible,mode)
            np.testing.assert_allclose(wanted,leg,atol=1.e-12,rtol=0)
            activity=(raw!=leg).any(1)
            require(not (activity&~zero).any(),'moving')
        if mode in taper.LIMITS:
            with np.load(area/'mask/alert'/(doc['layout']+'.npz')) as a:
                want,activity=ramp(mode,ob,doc,a['log'])
            np.testing.assert_allclose(want,req,atol=1.e-11,rtol=0)
        stops=holds(ob[:,0],zero.astype(int),z['plant'][:,:7])
        episodes=[]
        for a,b in np.flatnonzero(np.diff(np.r_[0,zero,0])).reshape(-1,2):
            if a==0:continue
            step=int(ob[a,1])
            goal=doc['tasks'][step][2]
            h=ob[a:b,4]
            err=np.degrees(np.angle(np.exp(1j*(h-goal))))
            d=np.abs(np.degrees(np.angle(np.exp(1j*(h-h[0])))))
            episodes.append(dict(start_ms=int(a*20),step=step+1,until_ms=int(b*20),
                transition=int(activity[a:b].sum()),x_before=float(np.max(cmd[max(0,a-10):a,0])),
                max_hip_jump=float(abs(leg[a,:4]-leg[a-1,:4]).max()),
                raw_jump=float(abs(raw[a,:4]-leg[a-1,:4]).max()),start_deg=err[0],end_deg=err[-1],
                spin120=abs(ob[a+6,5]) if b>a+6 else None,drift=d.max()))
        margins=[5.-x['result']['error_deg']-x['result']['yaw_pad_deg'] for x in doc['geometry']
                 if 'yaw_pad_deg' in x['result'] and x['result']['reason'] in ('geometry_ok','outside_arrival')]
        return dict(first=first*20 if first>=0 else -1,modified=int(activity.sum()),
            while_blocked=int(np.sum(activity&(ob[:,7]>0))),while_review=int(np.sum(activity&(ob[:,18]>0))),
            raw=raw_hash,corrections=summary['triggers'],margin=min(margins),
            peak_rotation=max(x['peak_deg'] for x in stops),peak_shift_mm=max(x['peak_mm'] for x in stops),
            baseline=sha(old),old_steps=len(nominal['replies']),old_reason=nominal['reason'],
            old_end_ms=nominal['events'][-1]['ms']),episodes

def prior(site):
    ref,=[r for r in read(OLD/'汇总/积分.csv') if r['site']==site and r['strategy']=='pulse'
          and r['plan']!='buffer' and r['kind']==CLEAR]
    f=OLD/ref['source']
    require(sha(f)==ref['trace'],'reference')
    return f

def one(args):
    root,cfg,model,t,receipt=args
    site,mode,k=t
    branch=root/site[0]/mode
    key=[site,k,'lookout']
    with trial.control(mode if mode in taper.LIMITS else 'base'):
        groups=score((branch,cfg,model,key,receipt))
    row,=groups[0]
    path=branch.parent/row['source']
    require(sha(path)==row['trace']==receipt['record']['trace'],'audit identity')
    if site[0]=='U':
        ref=next((branch.parent/'base'/k/'lookout').rglob(site+'_sr9_flat_clean/trace.npz'))
    else:ref=prior(site)
    check,episodes=compare(ref,path,mode,k)
    row.update(check)
    row['source']=str(path.relative_to(root.parent))
    require(row['reason']=='complete' or not int(row['post_review_nonzero']),'post review')
    print('CHECKED',site,mode,k,row['reason'],row['steps'],round(row['margin'],3),flush=True)
    for g in (*groups,episodes):
        for r in g:r.update(strategy=mode,site=site,kind=k)
    return (*groups,episodes)

def rank(rows,modes):
    marks={}
    for i,m in enumerate(modes):
        sub=[r for r in rows if r['strategy']==m]
        require(len(sub)==len(DEV) and {r['site'] for r in sub}==set(DEV),'dev')
        marks[m]=[sum(int(r['chosen']) for r in sub),sum(int(r['steps']) for r in sub),
          min(float(r['margin']) for r in sub),-sum(int(r['end_ms']) for r in sub),-i]
    return dict(mode=max(marks,key=marks.get),rank=marks)

def audit(root,out,n,stage,what):
    control=batch if what=='blend' else trial
    cfgs,tasks=control.setup(stage)
    extra=dict(sources=batch.sources(),extra=None) if control==batch else None
    return collect(root,out,n,cfgs,tasks,extra,stage,what)

def collect(root,out,n,cfgs,tasks,extra,stage,what):
    design=load(root/'设计.json')
    require(design==dict(inputs=trial.inputs(),extra=extra,device=False,parent=trial.PIN,tasks=[list(t) for t in tasks],plans=cfgs),'roster')
    receipts=load(root/'回执.json')
    model=study.model()
    jobs=[(root,cfgs[t[0][0]],model,t,r) for t,r in zip(tasks,receipts,strict=True)]
    with ProcessPoolExecutor(n) as pool:checks=list(pool.map(one,jobs))
    groups=[[r for task in rows for r in task] for rows in zip(*checks,strict=True)]
    out.mkdir()
    for label,part in zip(('任务','签收','点检','时序','入区','回零'),groups,strict=True):
        if part:save(out,label,part)
    if stage=='dev':
        selection=rank(groups[0],blend.LENGTH if what=='blend' else taper.LIMITS)
        print(selection,flush=True)
        write(out/('切换选择.json' if what=='blend' else '选择.json'),selection)

if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:6])
