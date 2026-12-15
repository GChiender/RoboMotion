"""Native samples of the support contact experiment."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import stand as s, gravity, touch


def validate(sim,cmd,lag):
    t=sim['t_ns']
    s.require(list(sim['joint_names'])==list(s.dyn.JOINTS) and sim['dq'].shape==(len(t),16)
              and np.all(np.isfinite(sim['dq'])) and np.diff(t).max()<=500000,'layout or clock')
    np.testing.assert_array_equal(s.effective(t,cmd,lag),sim['effective_command_index'])


def trace(args):
    base,archive,out,name,tag,params=args
    key=name+'_'+tag
    w,phases,urdf=s.read_case(base,name)
    phases=phases[-2:]
    obs,hist,proof=s.prepare(w,phases)
    card,bots=s._load(s.SOURCE)
    s.require(card['urdf_sha256']==urdf,'urdf')
    bot=touch.leg_only(bots['ref_j'],params)
    R=np.asarray(gravity.static(w,phases[0][1],bot.model)['sensor_to_body'])
    delay=card['effective_parameters']
    lag=s.dyn.parameter_arrays(delay)[0]
    sim=s.dyn.simulate(bot,*hist[:2],gravity.initial(hist[2],R),*hist[3:5],parameters=delay)
    sim=gravity.sensor(sim,R)
    validate(sim,hist[3],lag)
    scores,edges,v=s.score_one(w,phases,obs,hist,sim)
    old=json.loads((archive/(key+'.json')).read_text())
    for k,x in [('proof',proof),('scores',scores),('edges',edges),('params',params)]:
        s.require(old[k]==json.loads(json.dumps(x)),key+' '+k)
    with np.load(archive/(key+'.npz')) as stored:
        for k,x in dict(v,sim_board_ns=sim['t_ns'],command=hist[4],cmd_board_ns=hist[3],
                        sensor_to_body=R,lag_ns=lag).items():
            np.testing.assert_array_equal(stored[k],x)
    path=out/(key+'.npz')
    samples=dict(sim,cmd_board_ns=hist[3],command=hist[4],lag_ns=lag,sensor_to_body=R,
                 release_ns=np.int64(phases[-1][1]),target_fields=np.asarray(s.dyn.TARGET_FIELDS))
    with path.open('xb') as f:
        np.savez_compressed(f,**samples)
    with np.load(path) as back:
        for k,x in samples.items():
            np.testing.assert_array_equal(back[k],x)
    return dict(file=path.name,sha256=s.sha(path),samples=len(sim['t_ns']),source=s.sha(archive/(key+'.json')),
        urdf_sha256=urdf,command_sha256=proof['command_sha256'],solref=params)


def run(base,archive,out):
    out.mkdir()
    best=tuple(json.loads((archive/'frozen.json').read_text())['best'])
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(trace,[(base,archive,out,name,k,p) for name in s.CASE
                                   for k,p in [('baseline',touch.BASE),('fit',best)]]))
    s.write(out/'samples.json',dict(rows=rows,code=s.sha(Path(__file__)),frame='IMU in fitted sensor frame'))
    print(len(rows),sum(row['samples'] for row in rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
