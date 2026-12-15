"""SR9 sensitivity search in independent native ONNX rollouts. Historical SE2 input only."""
import json,sys
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_traction import steer
from s2r_contact import transfer,policy_closed,policy_clock
from s2r_transfer import timed
from s2r_rgb.inputs import require,sha,write,MS
from s2r_rgb import contact
from s2r_traction.grid import csv_out

TRAIN=('D1','CL2','CR1')
TEST=('D2','CL3','CR2')
BASE=(1.,0.,0.,0.,.59)
NAMES=('wheel_viscous','left_minus_mean','body_dx','body_dy','hip_armature')
BOUNDS=((.7,.85,1.,1.15,1.30),(-.18,-.09,0.,.09,.18),(-.020,-.010,0.,.010,.020),
        (-.020,-.010,0.,.010,.020),(.49,.54,.59,.64,.69))
LEGS=[i for i in range(16) if i%4!=3]
WHEELS=[3,7,11,15]
LIMIT=np.tile([.02,.02,.02,.15],4)
WORK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_jointloop/phase'


def sequence():
    rng=np.random.default_rng(120131)
    single={BASE[:j]+(x,)+BASE[j+1:] for j,z in enumerate(BOUNDS) for x in z}
    multi={tuple(float(rng.choice(s)) for s in BOUNDS) for _ in range(84)}
    return [BASE,*sorted((single|multi)-{BASE})]


def alter(m,p):
    damping,side,x,y,arm=p
    require(all(v in grid for v,grid in zip(p,BOUNDS)),'out of range')
    if tuple(p)==BASE:return
    for leg in contact.LEGS:
        wheel=m.joint(leg+'_foot_joint').dofadr[0]
        hip=m.joint(leg+'_hip_joint').dofadr[0]
        m.dof_damping[wheel]=damping+(side if leg.endswith('L') else -side)
        m.dof_armature[hip]=arm
    m.body('base_link').ipos[:2]+=[x,y]
    mj.mj_setConst(m,mj.MjData(m))


def project(sim,order):
    order=np.asarray(order,dtype=int)
    require(sorted(order.tolist())==list(range(16)),'axes')
    return sim[:,10+order+16*(np.arange(16)%4==3)]


def part(t,edges):
    a,b=edges
    return (t>=a+1000*MS)&(t<b-1000*MS)


def frequency(x):
    """Pooled spectral power on a fixed 50 Hz grid."""
    require(len(x)>=100,'too short')
    z=(x-x.mean(axis=0))*np.hanning(len(x))[:,None]
    f=np.fft.rfftfreq(16384,.02)
    ok=(f>=1.)&(f<=4.)
    v=np.fft.rfft(z,n=16384,axis=0)[ok]
    return float(f[ok][np.sum(abs(v)**2,axis=1).argmax()])


def ranking(ratios):
    require(set(ratios)==set(TRAIN),'training restriction')
    a,b,c=[ratios[k] for k in TRAIN]
    return .60*a+.15*b+.15*c+.10*max(a,b,c)


@lru_cache(maxsize=6)
def read(inputs,n):
    *args,prior=inputs
    raw,y,delta,proof=steer.read(*args,n,False)
    fp=prior/(n+'_sr9_0.npz')
    old=next(r for r in json.loads((prior/'policy.json').read_text()) if r['file']==fp.name)
    require(sha(fp)==old['sha256'] and delta==0 and old['proof']==proof,'archived inputs')
    lag=json.loads((prior/'design.json').read_text())['lag']
    t=y['board']
    state_i=raw['state_board_ns'].searchsorted(t,'right')-1
    imu_i=raw['imu_board_ns'].searchsorted(t,'right')-1
    require(np.all(np.diff(t)==20*MS) and min(state_i)>=0 and min(imu_i)>=0,'clock')
    require(list(raw['joint_names'])==list(contact.NAMES),'joint order')
    state=raw['state'][state_i]
    actual=state[:,:,0].copy()
    actual[:,WHEELS]=state[:,WHEELS,1]
    return raw,y,lag,fp,actual,raw['imu'][imu_i],old


def independent(cmd,clock,lag,p):
    """No references available to controller; physical parameters remain constant during the trial."""
    require(set(cmd)=={'cmd','cmd_board_ns'},'only SE2')
    real=transfer.set_spin
    def install(m,params):
        real(m,params)
        alter(m,p)
    def maker(u,t,_):
        with patch.object(transfer,'set_spin',install):
            return transfer.Independent(u,t,[1.,0.,1.,0.,0.],'sr9')
    with patch.object(timed,'Aligned',maker),patch.object(policy_clock,'WORK',WORK):
        return policy_closed.free(cmd,clock,lag,'hold')


def average_forces(values,t0):
    v=np.array(values)
    require(len(v)%4==0 and v.shape[1:]==(4,) and np.isfinite(v).all(),'force clock')
    return t0+np.arange(1,len(v)//4+1)*2*MS,v.reshape(-1,4,4).mean(1)


def evaluate(inputs,n,p,save=None):
    raw,y,lag,fp,actual,imu,old=read(inputs,n)
    actor=independent(policy_closed.bare(raw),y['board'],lag,p)
    if save is None:
        diag,v=timed.compare(actor,y,raw)
    else:
        advance=mj.mj_step
        ids=contact.ids(actor.world.model)
        loads=[]
        def tap(m,d):
            advance(m,d)
            require(m.opt.timestep==.0005,'wrong timestep')
            loads.append(contact.normals(m,d,ids))
        with patch.object(mj,'mj_step',tap):
            diag,v=timed.compare(actor,y,raw)
        require(len(loads)==len(y['board'])*40,'force count')
        ft,forces=average_forces(loads,y['board'][0])
    v.update(delay_ticks=actor.delay,shaped=actor.shaped,walk=actor.walking,
             command=y['command'],edges=y['edges'])
    if tuple(p)==BASE:
        with np.load(fp) as z:
            require(set(v)==set(z.files),'fields')
            for k in v:np.testing.assert_array_equal(v[k],z[k])
    order=[list(v['axis_names']).index(j) for j in contact.NAMES]
    est=project(v['sim'],order)
    err=est-actual
    rms=lambda x:float(np.mean(x*x)**.5)
    axes=np.mean(err**2,axis=0)**.5
    np.testing.assert_allclose(diag['per_axis_rmse_rad_or_rad_s'],axes,rtol=0,atol=1e-12)
    modes=[]
    for edge in v['edges']:
        use=part(y['board'],edge)
        real_f=frequency(actual[use][:,WHEELS])
        sim_f=frequency(est[use][:,WHEELS])
        modes.append([real_f,sim_f])
    # Frequency is a tuning term for D1 only. No strong periodic gait is assumed for C.
    df=float(np.mean([abs(a-b) for a,b in modes]))
    leg=rms(err[:,LEGS]); wheel=rms(err[:,WHEELS]);gyro=rms(v['sim'][:,7:10]-imu[:,3:6])
    yaw=diag['yaw_rmse_deg']; tilt=diag['tilt_error_deg']
    joint=leg/.08+wheel/2.
    loss=joint+.6*gyro/.5+.45*tilt/2.+.45*yaw/5.+(.40*df/.06 if n=='D1' else 0)
    if not diag['stable']:loss+=1.e3
    data=dict(source=n,params=list(p),stable=bool(diag['stable']),score=loss,leg=leg,wheel=wheel,gyro=gyro,
         yaw=yaw,tilt=tilt,peak_deg=diag['tilt_error_peak_deg'],drift_m=diag['peak_drift_m'],
         worst_leg=diag['worst_leg_rmse'],worst_wheel=diag['worst_wheel_rmse'],final_yaw=diag['final_error_deg'],
         passed=int(sum(axes<=LIMIT)),frequency=modes)
    if save is not None:
        cmd_t=raw['cmd_board_ns']
        sl=(cmd_t>=y['board'][0]-100*MS)&(cmd_t<=y['board'][-1])
        with save.open('xb') as f:
            np.savez_compressed(f,**v,predict=est,actual=actual,imu=imu,cmd_t=cmd_t[sl],se2=raw['cmd'][sl],
               joint_names=contact.NAMES,params=p,normal_time=ft,normal_N=forces)
        data.update(file=save.name,sha256=sha(save),prior=sha(fp),input_hash=old['proof'])
    return data


def attempt(job):
    inputs,n,p=job
    require(n in TRAIN,'holdout not allowed')
    try:return evaluate(inputs,n,p)
    except (ValueError,ArithmeticError,RuntimeError) as exc:
        return dict(source=n,params=list(p),stable=False,score=1e4,error=str(exc))


def shortlist(results):
    return [tuple(r['params']) for r in sorted(results,key=lambda r:(r['score'],r['params'])) if r['stable']]


def train(inputs,out):
    out.mkdir()
    ps=sequence()
    write(out/'design.json',dict(script=sha(Path(__file__)),train=TRAIN,check=TEST,names=NAMES,
         base=BASE,bounds=BOUNDS,first=ps,seed=120131,refine='single coordinate neighbours of best 3 on D1',
         second='12 best D1 excluding baseline, plus baseline; rank .60 D1 + .15 CL2 + .15 CR1 + .10 max normalized scores'))
    with ProcessPoolExecutor(max_workers=5) as pool:
        def run(cases,items):
            return list(pool.map(attempt,[(inputs,n,p) for n in cases for p in items]))
        first=run(['D1'],ps)
        write(out/'coarse.json',first)
        best=shortlist(first)
        print('first',len(first),best[:4],flush=True)
        neighbours={p[:i]+(v,)+p[i+1:] for p in best[:3] for i,g in enumerate(BOUNDS) for v in g}
        second=run(['D1'],sorted(neighbours-set(ps)))
        write(out/'fine.json',second)
        final=[BASE]+[p for p in shortlist(first+second) if p!=BASE][:12]
        extra=run(['CL2','CR1'],final)
        write(out/'slow.json',extra)
    rows={(v['source'],tuple(v['params'])):v for v in first+second+extra}
    scores=[]
    for p in final:
        rel={n:rows[n,p]['score']/rows[n,BASE]['score'] for n in TRAIN}
        stable=all(rows[n,p]['stable'] for n in TRAIN)
        scores.append(dict(params=p,rank=ranking(rel),relative=rel,stable=stable))
    # Keep an alternative even if the unchanged baseline wins.
    candidate=min([v for v in scores[1:] if v['stable']],key=lambda v:v['rank'])
    write(out/'frozen.json',dict(order=scores,candidate=candidate,plan=sha(out/'design.json'),
               scores={k:sha(out/(k+'.json')) for k in ['coarse','fine','slow']}))
    print('frozen',candidate,flush=True)


if __name__=='__main__':
    *sources,dest=map(Path,sys.argv[1:])
    train(tuple(sources),dest)
