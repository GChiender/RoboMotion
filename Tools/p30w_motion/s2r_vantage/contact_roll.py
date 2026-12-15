"""Frozen parameter contrasts on conditional historical prefixes and separate MIT replay."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_blind.rear_geo import mj,s,flt,change,OLD,checked,g,e,p,q
from s2r_watch.fit_roll import evaluate,LABELS,NS
from s2r_detour.drive_fit import require,series,versions
from s2r_detour.drive_balance import constants,record,audit,window
from .contact_grid import GRID,BASE,cone,effective,best,settings,expanded

ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'unit_tests/task_p30w_s2r_vantage/contact/plan.md'
PRIOR=ROOT/'unit_tests/task_p30w_s2r_detour/drive/正式'
PIN='76638e8715e31037e00933cc3946d2e77df047a1d409ee6624c1f2f714a26528'


def versions_now():
    return dict(upstream=versions(),sources={p.name:e.sha(p) for p in sorted(Path(__file__).parent.glob('contact_*.py'))},
        plan=e.sha(PLAN),previous=e.sha(PRIOR/'回执.json'),mujoco=mj.__version__,numpy=np.__version__)


def setup(engine,original,mu,loss,ratio):
    require(change(engine,original,'a54')==.003 and (mu,loss,ratio) in settings(),'model')
    w=engine.world
    params=constants(w)
    m=w.model
    ids=[m.geom(name+'_foot_0').id for name in LABELS]
    require(m.opt.timestep==.0005 and m.opt.cone==1 and m.geom(0).name=='floor' and m.npair==0,'fixed engine')
    np.testing.assert_array_equal(m.geom_friction[ids,0],.7)
    np.testing.assert_array_equal(effective(m,ids,mu),mu)
    m.dof_frictionloss[w.vi[-4:]]=loss
    require(m.opt.impratio==3.,'tangential impedance')
    m.opt.impratio=ratio
    if (mu,loss,ratio)!=(*BASE,3.):mj.mj_setConst(m,mj.MjData(m))
    return params,ids


def capture(w,mu,ids,do):
    steps=[];advance=mj.mj_step
    def step(m,d):
        advance(m,d)
        row=np.zeros((4,4))
        for k,c in enumerate(d.contact):
            require(c.geom1==0 and c.geom2 in ids and c.dim==3 and
                    c.friction[0]==c.friction[1]==mu,'unexpected pair')
            v=np.empty(6)
            mj.mj_contactForce(m,d,k,v)
            fraction=cone(v,mu)
            row[ids.index(c.geom2)]+=v[0],v[0]*fraction,v[0]*(fraction>=.99),np.hypot(*v[1:3])
        steps.append(row)
    with patch.object(mj,'mj_step',step):
        z,clip=record(w,'base',None,np.zeros(4),None,do)
    z['cone']=np.array(steps)
    np.testing.assert_array_equal(z['cone'][:,:,0],z['loads'][:,:,0])
    require(not clip,'clipped')
    return z,clip


def summary(entries,loads,loss):
    for item in entries:
        i=LABELS.index(item['wheel_axis'])
        packed=loads[item['start_ms']*2:item['end_ms']*2,i]
        N,Q,Y,T=packed.sum(axis=0)
        vmin=item['real_v_min'];vmax=item['real_v_max']
        center=item['real_contact_center']
        lo=center-(0 if vmin>.05 else loss)
        hi=center+(0 if vmax<-.05 else loss)
        # Prior sensitivity allowed a maximum friction of 1.5 N m.
        L=item['sensitivity_lo']+(0 if vmin>.05 else 1.5-loss)
        H=item['sensitivity_hi']-(0 if vmax<-.05 else 1.5-loss)
        c=item['sim_contact']
        require(abs(item['sim_joint_constraint'])<=loss+1e-5 and L<=lo+1e-10 and hi<=H+1e-10,'bounds')
        item.update(load_count=int(sum(packed[:,0]>1.)),utilization=Q/N if N else None,
            near_limit=Y/N if N else None,mean_shear=T/len(packed),loss_low=lo,loss_high=hi,
            loss_gap=max(0.,lo-c,c-hi),wide_low=L,wide_high=H,wide_gap=max(0.,L-c,c-H))
    return entries


def shifted(entries,obs,full):
    out=[]
    t,_,y=obs
    clock=full['state_ns']
    measured=full['state'][:,12:,1]
    speed=g.sample(clock,measured,np.array([50,80])*NS)
    accel=(speed[1]-speed[0])/.03
    mean=window(clock,measured,50,80)
    effort={j:window(t,y,50+j,80+j) for j in range(-4,5)}
    keys=('group','case','slot','given','wheel_axis','mu','friction','ratio')
    for r in entries:
        if r['start_ms']!=50:continue
        i=LABELS.index(r['wheel_axis'])
        for j,x in effort.items():
            low,hi=expanded(r['real_Hdot'],x[i],mean[i],accel[i],r['real_v_min'],r['real_v_max'],r['friction'])
            if not j:np.testing.assert_allclose([low,hi],[r['wide_low'],r['wide_high']],atol=1e-10)
            value=r['sim_contact']
            out.append(dict(**{k:r[k] for k in keys},offset_ms=j,shift_effort=x[i],sim_contact=value,
                            wide_low=low,wide_high=hi,gap=max(0.,low-value,value-hi)))
    return out


def task(job):
    case,at,order,h,pair,out,obs,full=job
    group='dev' if case in q.TRAIN else 'review'
    with np.load(checked(OLD/group/(case+'.npz'))) as a,np.load(checked(OLD/group/(case+'_given.npz'))) as z:
        prior=dict(a);prior.update(dict(z))
    with np.load(checked(OLD/group/(case+'_measured.npz'))) as m:ref=dict(m)
    require(prior['at']==ref['at']==at and list(prior['order'])==list(order),'identity')
    with np.load(PRIOR/(case+'.npz')) as data:
        history={k:data[k] for k in data.files if '_free_' in k or '_base_' in k}
    engine=p.s.world();original=engine.world.model
    forward=p.y.f.forecast
    wrench=p.g.wrench
    scores=[];axes=[];balances=[];samples={};offsets=[]
    for given in (0,1):
        branch='a54'+('_given' if given else '')
        tape=prior[branch+'_tape'] if given else None
        def run(*args):
            # time_predict records a 61 ms wire diagnostic hardcoded to mu=0.7.
            # Use the original physical wrench and audit all 400 steps in capture.
            with patch.object(p.g,'wrench',wrench):
                return forward(*args,frozen=tape)
        def do():
            with patch.object(p.y.f,'forecast',run):
                return flt.candidate(engine,at,order,list(prior['axes']),prior['par'],h,prior['profile'],pair,prior['lag'],10.)
        for index,(mu,loss,ratio) in enumerate(settings()):
            params,ids=setup(engine,original,mu,loss,ratio)
            z,clip=capture(engine.world,mu,ids,do)
            if given:np.testing.assert_array_equal(z['tape'],tape)
            key=dict(group=group,case=case,mu=mu,friction=loss,slot=index,ratio=ratio)
            if ratio==3. and (mu,loss) in (BASE,(.7,0.)):
                tag='base' if loss else 'free'
                for col in ('dense','commands','loads','tape','balance'):
                    np.testing.assert_array_equal(z[col],history[f'{branch}_{tag}_{col}'])
            row,points=evaluate('a54',key,'full',given,z,ref,clip)
            row.update(trace=p.y.digest(*(z[c] for c in ('dense','commands','loads','tape','balance','cone'))))
            scores.append(row);axes.extend(points)
            traces=audit(dict(**key,given=given),z,obs,full,prior['par'],params)
            balances.extend(summary(traces,z['cone'],loss))
            offsets.extend(shifted(traces,obs,full))
            samples[f'v{given}_{index}']=g.sample(p.td,z['dense'][:,38:42],ref['state_ns'])
    samples.update(state_ns=ref['state_ns'],measured=ref['state'][:,12:,1])
    with (out/(case+'.npz')).open('xb') as f:np.savez_compressed(f,**samples)
    print(case,len(scores),flush=True)
    return scores,axes,balances,offsets


def launch(main,old,out,group):
    require(group in ('dev','review'),'group')
    development=group=='dev'
    cases=q.TRAIN if development else q.REVIEW
    if development:out.mkdir()
    else:
        info=json.loads((out/'开发冻结.json').read_text())
        require(info['versions']==versions_now() and all(e.sha(out/f)==v for f,v in info['hashes'].items()),'changed')
    require(e.sha(PRIOR/'回执.json')==PIN,'prior')
    previous=json.loads((PRIOR/'回执.json').read_text())
    jobs=[];sources={}
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        at=r['target_board_ns'][j]
        prefix=s.history.cut(r,at)
        lag,err,phase,pair,profile,h=s.prefix(prefix,at,order)
        folder=OLD/group
        with np.load(checked(folder/(k+'.npz'))) as z:
            np.testing.assert_array_equal(z['lag'],lag)
            np.testing.assert_array_equal(z['profile'],profile)
        sources[k]=dict(sha=e.sha(path),at=int(at),lag=lag.tolist())
        require(previous['inputs'][k]==sources[k] and e.sha(PRIOR/(k+'.npz'))==previous['files'][k+'.npz'],'source')
        full={}
        with np.load(checked(folder/(k+'_measured.npz'))) as x:
            np.testing.assert_array_equal(x['ref'],r['target'][q.ids(r,j)][:,order,:6])
            for tag in ('imu','state'):
                stamps=r[tag+'_board_ns']-at
                mask=(stamps>=-10*NS)&(stamps<=210*NS)
                full[tag+'_ns']=stamps[mask]
                full[tag]=r[tag][mask] if tag=='imu' else r[tag][mask][:,order]
                take=(stamps>0)&(stamps<=200*NS)
                np.testing.assert_array_equal(x[tag+'_ns'],stamps[take])
                np.testing.assert_array_equal(x[tag],r[tag][take] if tag=='imu' else r[tag][take][:,order])
        with np.load(checked(folder/(k+'_given.npz'))) as data:
            clock=r['target_board_ns']
            stamps=at+p.td[:-1,None]-lag[None,:]*s.T
            idx=clock.searchsorted(stamps,'right')-1
            require(idx.min()>=0 and (stamps-clock[idx]).max()<4*NS,'MIT coverage')
            np.testing.assert_array_equal(r['target'][idx,order,:6],data['a54_given_tape'])
        obs=series(r,order,lag,at,-10,210)
        jobs.append((k,at,order,h,pair,out,obs,full))
    require(tuple(j[0] for j in jobs)==cases,'case coverage')
    rows=[];axes=[];balances=[];times=[]
    with ProcessPoolExecutor(3) as pool:
        for values,points,traces,shifts in pool.map(task,jobs):
            rows.extend(values);axes.extend(points);balances.extend(traces);times.extend(shifts)
    require(len(rows)==128 and len(axes)==2432 and len(balances)==1536 and len(times)==4608,'count')
    tag='开发' if development else '复查'
    e.table(out/(tag+'转向.csv'),rows)
    e.table(out/(tag+'分轴.csv'),axes)
    e.table(out/(tag+'接触.csv'),balances)
    e.table(out/(tag+'时移.csv'),times)
    receipt=dict(versions=versions_now(),runs=len(rows),verified_prior=16,inputs=sources,
                    hashes={a.name:e.sha(a) for a in sorted(out.iterdir()) if a.is_file()})
    if development:
        used=[r for r in rows if r['given']==0 and r['ratio']==3.]
        receipt.update(selection=best(used,cases),leave_one={c:best([r for r in used if r['case']!=c],
                [k for k in cases if k!=c]) for c in cases})
        print(receipt['selection'],receipt['leave_one'])
    e.write(out/(tag+'冻结.json'),receipt)


if __name__=='__main__':launch(*map(Path,sys.argv[1:4]),sys.argv[4])
