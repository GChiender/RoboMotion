"""Common front calf lag as a simulation sensitivity parameter only."""
import sys,copy,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import stand as s,gravity,calf,onset
from .native_trace import validate

GRID=list(range(13))


def config(old,ms):
    s.require(type(ms) is int and ms in GRID,'grid')
    d=copy.deepcopy(old)
    for name in calf.NAMES:
        s.require(d[name]['delay_ms']==0,'initial lag')
        d[name]['delay_ms']=ms
    return d


def one(args):
    base,n,p,ms,out=args
    w,phases,urdf=s.read_case(base,n)
    phases=phases[-2:]
    obs,short,proof=s.prepare(w,phases)
    hist=s.dyn.inputs(dict(w,t0_ns=short[0],t1_ns=short[1]),history_ns=max(GRID)*s.MS)
    for i in (3,4):np.testing.assert_array_equal(hist[i][-len(short[i]):],short[i])
    proof['extended_sha256']=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest()
    s.check_heart(w['raw_target'][hist[7]:hist[7]+len(hist[3]),:,6])
    card,bots=s._load(s.SOURCE)
    s.require(card['urdf_sha256']==urdf,'source')
    bot=onset.change(bots['ref_j'],p)
    R=np.asarray(gravity.static(w,phases[0][1],bot.model)['sensor_to_body'])
    par=config(card['effective_parameters'],ms)
    lag=s.dyn.parameter_arrays(par)[0]
    sim=s.dyn.simulate(bot,*hist[:2],gravity.initial(hist[2],R),*hist[3:5],parameters=par)
    sim=gravity.sensor(sim,R)
    validate(sim,hist[3],lag)
    scores,edges,v=s.score_one(w,phases,obs,hist,sim)
    a=phases[-1][1]
    t=w['send_ns']-a
    mask=(t>=0)&(t<50*s.MS)
    early=[]
    for name in calf.NAMES:
        j=list(w['joint_names']).index(name)
        dq=np.interp(t[mask],sim['t_ns']-a,sim['dq'][:,j])
        early.append(float(np.mean((dq-w['dq'][mask,j])**2)))
    tag='lag'+str(ms)
    row=dict(segment=n,model=tag,ms=ms,proof=proof,scores=scores,edges=edges,early_mse=early)
    if ms==0:
        with np.load(base.parent/'越阈复核'/(n+'_probe.npz')) as src:
            for k in ('q','dq','gyro','t_ns','tau','quat_xyzw'):np.testing.assert_array_equal(src[k],sim[k])
    if out:
        stem=n+'_'+tag
        with (out/(stem+'.npz')).open('xb') as f:
            np.savez_compressed(f,**sim,release_ns=np.int64(a),cmd_board_ns=hist[3],command=hist[4],
                    sensor_to_body=R,lag_ns=lag,target_fields=np.asarray(s.dyn.TARGET_FIELDS))
        s.write(out/(stem+'.json'),row)
    return row


def run(base,out):
    out.mkdir()
    prereq=base.parent/'越阈复核/frozen.json'
    p=tuple(json.loads(prereq.read_text())['best'])
    s.require(p in onset.GRID,'upstream')
    s.write(out/'plan.json',dict(grid_ms=GRID,code=s.sha(Path(__file__)),train=calf.TRAIN,check=calf.TEST,
        upstream=s.sha(prereq),friction_solref_solimp=p))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(one,[(base,n,p,ms,None) for ms in GRID for n in calf.TRAIN]))
        ranking=[onset.rank(train[i:i+2],train[:2]) for i in range(0,len(train),2)]
        best=min((x,m) for m,x in enumerate(ranking) if x is not None)[1]
        s.write(out/'frozen.json',dict(train=train,ranking=ranking,best=best))
        rows=list(pool.map(one,[(base,n,p,ms,out) for n in s.CASE for ms in dict.fromkeys([0,best])]))
    s.tables(out,rows)
    print('best',best)
    for row in rows:
        if row['segment'] in calf.TRAIN:s.require(row in train,'repeat')
        q=onset.pairs(row)
        print(row['segment'],row['model'],[(r['passed_axes'],r['passed']) for r in row['scores'].values()],
              [round(q[n]['real_minus_sim_ms'],2) if q[n] else None for n in calf.NAMES],
              sum(p['interval_within_4ms'] for p in q.values() if p),sum(bool(p) for p in q.values()))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
