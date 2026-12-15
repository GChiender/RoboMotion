"""Diagonal support imbalance and an effective mass at the existing trunk centre."""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import copy,itertools,sys,json,hashlib
import mujoco as mj
import numpy as np
from . import support as s,doubles
from .support import st,write,sha,MS,require

GRID=list(itertools.product((0.,2.,4.,6.,8.),(-.012,0.,.006,.012,.018,.024)))
BASE=(0.,0.)
PROFILE=(0.,0.,3.)


def modify(bot,p):
    require(p in GRID,'support bounds')
    if p==BASE:return bot
    m=copy.copy(bot.model)
    j=[m.joint(name+'_calf_joint').qposadr[0] for name in ('FL','RL','FR','RR')]
    require(not m.qpos0[j].any(),'reference')
    m.qpos0[j]=np.array([1,-1,-1,1])*p[1]
    m.body_mass[m.body('base_link').id]+=p[0]
    mj.mj_setConst(m,mj.MjData(m))
    return replace(bot,model=m)


def one(args):
    src,d,out,n,tag,p=args
    if n.startswith('A'):
        w,_,events=doubles.data(src,d)
        phases=events[int(n[1])]
        obs,short,proof=st.prepare(w,phases)
        hist=st.dyn.inputs(dict(w,t0_ns=short[0],t1_ns=short[1]),history_ns=12*MS)
        st.check_heart(w['raw_target'][hist[7]:hist[7]+len(hist[3]),:,6])
        proof['extended_sha256']=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest()
        R=np.eye(3)
        previous='A场连贯性'
    else:
        w,phases,obs,hist,proof,_,R,_=s.setup(src,n)
        previous='前髋分离'
    robot,par=doubles.model('best',PROFILE)
    bot=modify(robot,p)
    sim,depth=s.simulate(bot,hist,R,par)
    scores,edges,_=st.score_one(w,phases,obs,hist,sim)
    row=dict(segment=n,model=tag,params=p,proof=proof,scores=scores,edges=edges,depth_mm=float(depth.max()*1000))
    if out:
        if p==BASE:
            path=out.parent/previous/(n+'_best.npz')
            with np.load(path) as z:
                for k,x in sim.items():np.testing.assert_array_equal(z[k],x)
        else:
            path=out/(n+'_'+tag+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**sim,cmd_board_ns=hist[3],command=hist[4],target_fields=st.dyn.TARGET_FIELDS,
                        sensor_to_body=R,lag_ns=st.dyn.parameter_arrays(par)[0],depth_m=depth)
        write(out/(n+'_'+tag+'.json'),dict(row,trace_sha256=sha(path),source_folder=path.parent.name,trace=path.name))
    return row


def ranking(row):
    if row['depth_mm']>10:return None
    v=row['scores']
    sample=s.rank([dict(row,edges={'release':row['edges']['A0_release']})])
    x=np.array(v['A0_hold']['leg_rad'])[2::3]
    return [sample[:2]+(float(x.max()),float(np.mean(x*x)**.5),sample[3]),sample]


def run(src,d,out):
    up=out.parent/'前髋分离/frozen.json'
    require(tuple(json.loads(up.read_text())['best'])==PROFILE,'hypothesis changed')
    out.mkdir()
    names=['A0','A1','A2','A3','B6','C79','C184','D27']
    write(out/'plan.json',dict(grid=GRID,train=names[:1],test=names[1:],upstream=sha(up),prior=PROFILE,
        script=sha(Path(__file__)),columns=['trunk_point_mass_kg','calf_diagonal_ref_rad']))
    with ProcessPoolExecutor(max_workers=8) as pool:
        train=list(pool.map(one,[(src,d,None,'A0','train',p) for p in GRID]))
        rank=[ranking(r) for r in train]
        support,whole=[min((q[j],p) for q,p in zip(rank,GRID) if q is not None)[1] for j in range(2)]
        choice={'base':BASE,'standing':support,'whole':whole}
        print('selection',choice,flush=True)
        write(out/'frozen.json',dict(choice=choice,train=train,rank=rank))
        rows=list(pool.map(one,[(src,d,out,n,k,p) for n in names for k,p in choice.items()]))
    for r in rows:
        if r['segment']=='A0':require(dict(r,model='train') in train,'repeat')
    st.tables(out,rows)
    for r in rows:
        print(r['segment'],r['model'],[(m[-4:],int(x['passed']),x['passed_axes'],
             round(max(x['leg_rad']),4),round(max(x['gyro_rad_s']),4)) for m,x in r['scores'].items()])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
