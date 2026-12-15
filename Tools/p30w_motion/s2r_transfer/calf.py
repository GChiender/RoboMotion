"""One factor at a time: passive front calf motion after release."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import stand as s, gravity, touch
from .fit_sit import TRAIN,TEST
from .native_trace import validate

BASE=(4.5,.999)
GRID=[BASE]+[(a,.999) for a in (0.,1.5,3.)]+[(4.5,a) for a in (.995,.98,.95,.90,.80)]
NAMES=('FL_calf_joint','FR_calf_joint')
THIGH=(.055,1.)


def change(bot,p):
    s.require(p in GRID,'outside one-factor experiment')
    out=touch.leg_only(bot,THIGH)
    for name in NAMES:
        m=out.model
        j=m.joint(name).dofadr[0]
        s.require(m.dof_frictionloss[j]==BASE[0] and np.all(m.dof_solimp[j,:2]==BASE[1]),'origin')
        m.dof_frictionloss[j],m.dof_solimp[j,:2]=p
    return out


def one(args):
    base,n,p,out=args
    w,spans,urdf=s.read_case(base,n)
    spans=spans[-2:]
    obs,hist,proof=s.prepare(w,spans)
    card,bots=s._load(s.SOURCE)
    s.require(urdf==card['urdf_sha256'],'source')
    bot=change(bots['ref_j'],p)
    R=np.asarray(gravity.static(w,spans[0][1],bot.model)['sensor_to_body'])
    delay=card['effective_parameters']
    sim=s.dyn.simulate(bot,*hist[:2],gravity.initial(hist[2],R),*hist[3:5],parameters=delay)
    sim=gravity.sensor(sim,R)
    validate(sim,hist[3],s.dyn.parameter_arrays(delay)[0])
    scores,edges,v=s.score_one(w,spans,obs,hist,sim)
    a=spans[-1][1]
    t=w['send_ns']-a
    mask=(t>=0)&(t<50*s.MS)
    err=[]
    for name in NAMES:
        j=list(w['joint_names']).index(name)
        dq=np.interp(t[mask],sim['t_ns']-a,sim['dq'][:,j])
        err.append(float(np.mean((dq-w['dq'][mask,j])**2)))
    key='original' if p==BASE else 'probe'
    row=dict(segment=n,model=key,params=p,proof=proof,scores=scores,edges=edges,early_mse=err)
    if out:
        if p==BASE:
            with np.load(out.parent/'积分样本'/(n+'_fit.npz')) as src:
                for k,x in sim.items():np.testing.assert_array_equal(x,src[k])
        else:
            with (out/(n+'_probe.npz')).open('xb') as f:
                np.savez_compressed(f,**sim,release_ns=np.int64(a),cmd_board_ns=hist[3],command=hist[4],
                                    sensor_to_body=R,lag_ns=s.dyn.parameter_arrays(delay)[0])
        s.write(out/(n+'_'+key+'.json'),row)
    return row


def run(base,out):
    out.mkdir()
    s.write(out/'plan.json',dict(code=s.sha(Path(__file__)),train=TRAIN,check=TEST,grid=GRID,
        thigh=THIGH,objective='equal-weight mean of two axes per session, dq squared error first 50ms'))
    with ProcessPoolExecutor(max_workers=7) as pool:
        first=list(pool.map(one,[(base,n,p,None) for p in GRID for n in TRAIN]))
        ranking=[float(np.mean([r['early_mse'] for r in first if r['params']==p])) for p in GRID]
        pick=GRID[int(np.argmin(ranking))]
        s.write(out/'frozen.json',dict(best=pick,mse=ranking,train=first))
        rows=list(pool.map(one,[(base,n,p,out) for n in TRAIN+TEST for p in dict.fromkeys((BASE,pick))]))
    for row in rows:
        if row['segment'] in TRAIN:s.require(row in first,'determinism')
    s.tables(out,rows)
    print('best',pick,'RMS',np.sqrt(ranking))
    for row in rows:
        y=row['scores']
        pairs={r['joint']:r['pair'] for r in row['edges']['release']}
        print(row['segment'],row['model'],round(np.sqrt(np.mean(row['early_mse'])),5),
              [(r['passed_axes'],r['passed'],round(max(r['gyro_rad_s']),4)) for r in y.values()],
              [round(pairs[n]['real_minus_sim_ms'],2) if pairs[n] else None for n in NAMES])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
