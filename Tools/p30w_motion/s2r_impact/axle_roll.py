"""Offline pre-trigger rollouts with direct comparison to the m57 traces."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
from s2r_reserve.rr_roll import q,e,p,s,b,flt,NEED,observe
from s2r_visibility import brake_score as score
from .axle_core import GRID,change,np
ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'unit_tests/task_p30w_s2r_impact/axle/plan.md'
OLDER=ROOT/'unit_tests/task_p30w_s2r_reserve/rr/正式'

def versions():
    modules=(s,p,b,flt,score,p.y.f,p.g,q,p.y.gravity_run)
    return {f.name:e.sha(f)for f in [PLAN,*[Path(m.__file__)for m in modules],Path(__file__),Path(__file__).with_name('axle_core.py')]}

def simulate(job):
    k,at,pre,order,par,modes,out,full,replay=job
    eng=p.s.world()
    original=eng.world.model
    names=[e.AXES[i]for i in order]
    lag,err,phases,pair,profile,h=s.prefix(pre,at,order)
    saved=dict(axes=names,lag=lag,par=par,order=order,at=at,profile=profile)
    inside=b.lift
    forward=p.y.f.forecast
    def forecast():
        return flt.candidate(eng,at,order,names,par,h,profile,pair,lag,10.)
    for tag in modes:
        key=tag+('_given' if replay is not None else '')
        depth=change(eng,original,tag)
        def lift(w,h,at,order,names,bias):
            NEED(bias==-.003,'prior depth')
            return inside(w,h,at,order,names,-depth)
        def run(*args):
            if replay is None:return forward(*args)
            return forward(*args,frozen=past)
        if replay is not None:
            clocks,commands=replay
            t=at+np.arange(400)[:,None]*500000-lag[None,:]*500000
            j=clocks.searchsorted(t,'right')-1
            NEED(j.min()>=0 and (t-clocks[j]).max()<4*q.MS,'unsupported MIT')
            past=commands[j,np.arange(16),:6]
        with patch.object(b,'lift',lift),patch.object(p.y.f,'forecast',run):
            z,clip=observe(names,forecast)if full else forecast()
        if replay is not None:np.testing.assert_array_equal(z['tape'],past)
        saved[key+'_clip']=clip
        for col in ['dense','commands','H','loads','tape']+(['contact']if full else []):
            saved[key+'_'+col]=z[col]
    file=out/(k+('_given' if replay is not None else '')+'.npz')
    with file.open('xb')as f:(np.savez_compressed if full else np.savez)(f,**saved)
    print(k,len(modes),file.name,flush=True)
    return dict(case=k,prefix=p.y.digest(*[pre[key] for key in sorted(pre)]),sha256=e.sha(file),source=file.name)

def batch(o,main,cc,out,cases,modes,full):
    out.mkdir()
    path=o/'原厂策略闭环/坡度辨识01/冻结.json'
    NEED(e.sha(path)==p.y.gravity_run.FIXED,'gravity')
    par0=np.array(json.loads(path.read_text())['estimate']['full'])
    jobs=[];given=[]
    for k,r,j,order,file in q.events(main,cc):
        if k not in cases:continue
        at=r['target_board_ns'][j]
        par=par0.copy()
        if k in q.C:par[4:]=par[2:4]
        jobs.append((k,at,s.history.cut(r,at),order,par,modes,out,full,None))
        if full:
            t=r['target_board_ns']
            use=(t>=at-40*q.MS)&(t<=at+200*q.MS)
            given.append((*jobs[-1][:-1],(t[use],r['target'][use][:,order])))
    NEED(tuple(j[0]for j in jobs)==cases,'cases')
    with ProcessPoolExecutor(4)as pool:
        records=list(pool.map(simulate,jobs))
        if full:records.extend(pool.map(simulate,given))
    e.write(out/'预测.json',dict(jobs=records,versions=versions(),grid=GRID,modes=list(modes),gravity=e.sha(path)))

def evaluate(main,cc,out,cases,full):
    check=json.loads((out/'预测.json').read_text())
    NEED(check['versions']==versions(),'version drift')
    w=p.s.world().world
    prev=OLDER/('dev'if cases==q.TRAIN else 'review')
    for k,r,j,order,file in q.events(main,cc):
        if k not in cases:continue
        at=r['target_board_ns'][j]
        for suffix in (['','_given'] if full else ['']):
            target=out/(k+suffix+'.npz')
            NEED(next(d['sha256'] for d in check['jobs'] if d['source']==target.name)==e.sha(target),'modified')
            with np.load(target) as raw,np.load(prev/(k+'.npz')) as old:
                z=dict(raw)
                NEED(z['at']==at and np.array_equal(old['lag'],z['lag']),'alignment')
                if not suffix:
                    for key in ('m57','base'):
                        for col in ['dense','H','loads','commands','tape']+(['contact']if full else []):
                            np.testing.assert_array_equal(z[key+'_'+col],old[key+'_'+col])
            ids=q.ids(r,j)
            ref=r['target'][ids][:,order,:6]
            real=p.truth(r,at,order,w,z['par'])
            ti=r['imu_board_ns'];tj=r['state_board_ns']
            imu=r['imu'][(ti>at)&(ti<=at+200*q.MS)]
            state=r['state'][(tj>at)&(tj<=at+200*q.MS)][:,order]
            NEED(np.array_equal(real[4][:,-4:],state[:,12:,1]),'joint clock')
            data=dict(state=state,state_ns=real[3],imu=imu,imu_ns=real[1][1:],ref=ref,ref_ns=r['target_board_ns'][ids]-at,
                      prev=r['target'][j-1,order,:6],at=at,axes=z['axes'],prior_ns=tj[tj<at][-1]-at,prior=r['state'][tj<at][-1,order])
            for name in check['modes']:
                mode=name+suffix
                a,ax,bn,tk=score.group(k,z,real,ref,imu,mode)
                for side in ('RL','RR'):
                    a[side]=next(x['rmse']for x in ax if x['axis']==side+'_foot_joint'and x['band']=='all')
                yield a,ax,bn,tk,z,data

if __name__=='__main__':
    o,main,cc,out=map(Path,sys.argv[1:])
    batch(o,main,cc,out,q.TRAIN,['base',*GRID],False)
    e.table(out/'开发误差.csv',[r[0]for r in evaluate(main,cc,out,q.TRAIN,False)])
