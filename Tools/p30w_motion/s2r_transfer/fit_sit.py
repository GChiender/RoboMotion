"""Cross-record contact sensitivity. Does not alter the original model or any logs."""
from pathlib import Path
import sys,json,copy,itertools
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import mujoco as mj
from . import stand,gravity
from .stand import SOURCE,_load,read_case,prepare,require,dyn,score_one,sha,write,gate

GRID=list(itertools.product((.75,1.,1.25),(.005,.010,.015,.020),(.55,.70,.90)))
BASE=(1.,.005,.70)
TRAIN=('A0','B6')
TEST=('C79','C184','D27')


def change(bot,params):
    require(params in GRID,'out of bounds')
    scale,sec,mu=params
    m=copy.copy(bot.model)
    require(m.geom(0).name=='floor' and np.all(m.geom_solref[:,0]==.005)
            and m.geom(0).friction[0]==.5 and np.all(m.geom_friction[1:,0]==.70),'baseline')
    if scale!=1.:
        q=[m.joint(n).qposadr[0] for n in dyn.JOINTS[::4]]
        m.qpos0[q]*=scale
        mj.mj_setConst(m,mj.MjData(m))
    m.geom_solref[:,0]=sec
    m.geom_friction[1:,0]=mu
    return replace(bot,model=m)


def rank(rows):
    if any(r['depth_mm']>10 for r in rows):return None
    vals=[]
    for r in rows:
        for x in r['scores'].values():
            gate(x)
            vals.append(max(max(x['leg_rad'])/.02,max(x['wheel_rad_s'])/.15,
                max(x['gyro_rad_s'])/.05,x['gravity_rmse_deg'],x['gravity_max_deg']/3))
    return sum(v>1. for v in vals),max(vals),sum(vals)/len(vals)


def execute(args):
    base,name,params,out=args
    w,phases,_=read_case(base,name)
    card,bots=_load(SOURCE)
    bot=change(bots['ref_j'],params)
    phases=phases[-2:]
    obs,hist,proof=prepare(w,phases)
    mount=gravity.static(w,phases[0][1],bot.model)
    require(w['mono_ns'][w['send_ns'].searchsorted(obs[0])]>mount['last_rx_ns']
            and mount['until_ns']<=obs[0],'future data')
    R=np.array(mount['sensor_to_body'])
    delay=card['effective_parameters']
    depth=[]
    original=mj.mj_step
    def step(m,d):
        original(m,d)
        depth.append(float(-d.contact.dist.min(initial=0.)))
    with patch.object(mj,'mj_step',step):
        sim=dyn.simulate(bot,*hist[:2],gravity.initial(hist[2],R),*hist[3:5],parameters=delay)
    sim=gravity.sensor(sim,R)
    require(len(depth)==len(sim['t_ns'])-1,'lost contact samples')
    scores,edges,v=score_one(w,phases,obs,hist,sim)
    row=dict(segment=name,params=list(params),proof=proof,depth_mm=1000*max(depth),
       worst_contact_ns=int(sim['t_ns'][np.argmax(depth)]),scores=scores,pre=mount)
    if out:
        tag='baseline' if params==BASE else 'fit'
        stem=name+'_'+tag
        if tag=='baseline':
            with np.load(out.parent/'起点姿态'/(name+'_local.npz')) as a:
                for k in v:np.testing.assert_array_equal(a[k],v[k])
        with (out/(stem+'.npz')).open('xb') as f:
            np.savez_compressed(f,**v,depth_m=depth,sim_board_ns=sim['t_ns'],
                cmd_board_ns=hist[3],command=hist[4],sensor_to_body=R,lag_ns=dyn.parameter_arrays(delay)[0])
        write(out/(stem+'.json'),dict(row,model=tag,edges=edges,trace=stem+'.npz'))
    return row


def run(base,out):
    out.mkdir()
    write(out/'plan.json',dict(source=sha(base/'sessions.json'),code=sha(Path(__file__)),grid=GRID,
        train=TRAIN,check=TEST,depth_limit_mm=10,comparison='fail count then max and mean worst component',
        columns=['hip_reference_scale','solref_s','contact_sliding_friction']))
    with ProcessPoolExecutor(max_workers=9) as pool:
        first=list(pool.map(execute,[(base,n,p,None) for p in GRID for n in TRAIN]))
        scores=[dict(params=p,rank=rank(first[i*2:i*2+2])) for i,p in enumerate(GRID)]
        frozen=out/'frozen.json'
        valid=[r for r in scores if r['rank'] is not None]
        best=min(valid,key=lambda r:r['rank'])['params'] if valid else BASE
        write(frozen,dict(best=best,scores=scores,first=first))
        checks=list(dict.fromkeys([BASE,best]))
        cases=list(pool.map(execute,[(base,n,p,out) for n in TRAIN+TEST for p in checks]))
    for row in cases:
        if row['segment'] in TRAIN:
            i=GRID.index(tuple(row['params']))*2+TRAIN.index(row['segment'])
            require(row==first[i],'replay changed')
    for n in TRAIN+TEST:
        require(len({r['proof']['command_sha256'] for r in cases if r['segment']==n})==1,'different target')
    write(out/'scores.json',dict(selected_sha=sha(frozen),check=cases))
    stand.tables(out,[json.loads(p.read_text()) for p in sorted(out.glob('*.json'))
                        if p.stem.endswith(('_fit','_baseline'))])
    print('eligible',len(valid),'best',best)
    for row in cases:
        print(row['segment'],row['params'],round(row['depth_mm'],2),[(r['passed'],r['passed_axes'],
              round(max(r['gyro_rad_s']),4),round(r['gravity_rmse_deg'],3),round(max(r['leg_rad']),4),
              round(max(r['wheel_rad_s']),4)) for r in row['scores'].values()])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
