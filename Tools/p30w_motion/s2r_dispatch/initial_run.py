"""Predictions and development lock. No held-out trajectory loaded before freezing."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np
import mujoco as mj
from s2r_contact.catalog import sha,load,read,csv_out,require,write
from s2r_settle import short
from . import initial_state as est
from .initial import MODES,TRAIN,REVIEW,MS,choose,GUARD,WEIGHTS


WORK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_dispatch/initial'
short.au.WORK=short.e.SCRATCH=short.policy_clock.WORK=WORK
P=short.p
GYRO=['gx','gy','gz']
LIMIT=np.r_[P.LIMIT,[.05]*3]
FIELDS=('ticks','profile','fire','target_index')


def version():
    codes=[Path(__file__).with_name(n+'.py') for n in ('initial','initial_state','initial_run')]
    sources=[short,short.state,short.e,short.timing,est.dyn,est.speed]
    codes+=list(map(lambda m:Path(m.__file__),sources))
    return {str(p.relative_to(Path(__file__).resolve().parents[3])):sha(p) for p in codes}


def reference(folder,tag):
    path=folder/(tag+'.npz')
    index=next(r for r in read(folder/'轨迹.csv') if r['segment']==tag)
    require(sha(path)==index['sha256'],'old archive changed')
    with np.load(path) as z:return dict(z)


def predict_one(raw,b,order,i,reset):
    # Cut all real sensor streams. The speed request is the strictly earlier held value.
    t=b['board']
    at=int(t[i])
    onset=int(b['edges'][0,0])
    require(onset<at,'future anchor')
    pre=short.state.cut(raw,at)
    obs=short.state.estimate(pre,at,onset,order)
    clock=short.timing.anchor(obs['times'],at)
    c=raw['cmd_board_ns']
    k=c.searchsorted(at)
    req=short.hold(c[:k],raw['cmd'][:k],at,200*MS)
    require(max(*obs['last'],c[k-1])<at,'future sample')
    board=at+np.arange(-i,11,dtype=np.int64)*20*MS
    if reset.last is None:
        reset.last,_=short.e.create(req,board,b['lag'],clock[0])
    options,load0,info=est.estimate(reset.last.world,pre,obs,at,order)
    sims=[]
    actions=[]
    first=None
    for name in MODES:
        result=est.predict(req,board,b['lag'],i,obs,clock,reset,options[name])
        if first is None:first={k:result[k] for k in FIELDS}
        else:
            for f in FIELDS:np.testing.assert_array_equal(result[f],first[f])
        sim=result['sim']
        np.testing.assert_allclose(sim[0,2],info[0]+options[name][-1],rtol=0,atol=1.e-12)
        if sims:np.testing.assert_array_equal(sim[0,3:],sims[0][0,3:])
        sims.append(sim)
        actions.append(result['mit'])
    return dict(**first,sim=np.array(sims),mit=np.array(actions),initial=np.array(list(options.values())),
                load0=load0,diagnostic=info,cut=at,last=np.r_[obs['last'],c[k-1]],quiet=obs['quiet'],
                board=board[i+1:],request=req['cmd'][k-1])


def trial(job):
    inputs,old,dest,name,side=job
    raw,b=short.state.source(inputs,name)
    tag=short.a.signed(name,side)
    ref=reference(old,tag)
    reset=short.Reset()
    fits=[]
    order=b['order'].argsort()
    for j,i in enumerate(short.windows(b['board'],*b['edges'][side])):
        x=predict_one(raw,b,order,i,reset)
        for f in ('sim','mit',*FIELDS):
            np.testing.assert_array_equal(x[f][0] if f in ('sim','mit') else x[f],ref['sr9_'+f][j])
        for f,k in [('board','board'),('cut','start_ns'),('request','command')]:
            np.testing.assert_array_equal(x[f],ref[k][j])
        x.update(actual=b['actual'][i+1:i+11],gyro=b['imu'][i+1:i+11,3:6])
        for f in ('actual','gyro'):np.testing.assert_array_equal(x[f],ref[f][j])
        fits.append(x)
    require(len(fits)==len(ref['start_ns']),'comparison count')
    f=dest/(tag+'.npz')
    with f.open('xb') as stream:
        np.savez_compressed(stream,**{k:np.asarray([x[k] for x in fits]) for k in fits[0]},
              order=b['order'],modes=MODES,joint_names=raw['joint_names'],axis_names=b['axis_names'])
    print(tag,len(fits),f.stat().st_size,flush=True)
    return dict(source=name,segment=tag,n=len(fits),file=f.name,sha256=sha(f),reference=sha(old/f.name),
                raw=b['proof']['raw'],cmd=b['proof']['cmd'])


def values(folder):
    groups={}
    for r in read(folder/'轨迹.csv'):
        f=folder/r['file']
        require(sha(f)==r['sha256'],'bad trace')
        with np.load(f) as z:d=dict(z)
        require(tuple(d['modes'])==MODES and int(r['n'])==len(d['cut']),'mode/size')
        combined=d['sim'][:,:,1:,10:26][:,:,:,d['order']].copy()
        combined[:,:,:,P.WHEELS]=d['sim'][:,:,1:,26:42][:,:,:,d['order'][P.WHEELS]]
        err=np.concatenate([combined-d['actual'][:,None],d['sim'][:,:,1:,7:10]-d['gyro'][:,None]],axis=3)
        groups.setdefault(r['source'],[]).append((r['segment'],d,err))
    return groups


def agg(errors):
    columns=[P.WHEELS,[16,17,18],P.LEGS]
    return np.stack([np.mean(errors[:,:,[4,9]][:,:,:,indices]**2,axis=(0,3))**.5 for indices in columns],axis=2)


def select(folder):
    g=values(folder)
    require(tuple(g)==TRAIN,'train only')
    metrics=np.stack([agg(np.concatenate([x[2] for x in g[k]])) for k in TRAIN],axis=1)
    r=metrics/metrics[:1]
    win,raw,scores,ok=choose(r)
    tbl=[]
    for j,m in enumerate(MODES):
        for k,n in enumerate(TRAIN):
            for h,ms in enumerate([100,200]):
                vals=metrics[j,k,h]
                tbl.append(dict(mode=m,source=n,ms=ms,wheel=vals[0],gyro=vals[1],leg=vals[2],
                    wheel_ratio=r[j,k,h,0],gyro_ratio=r[j,k,h,1],leg_ratio=r[j,k,h,2],admissible=int(ok[j]),score=scores[j]))
        print('%s %.6f %d'%(m,scores[j],ok[j]),r[j].mean(1).round(4).tolist(),flush=True)
    csv_out(folder/'搜索.csv',tbl)
    return dict(selected=MODES[win],diagnostic=MODES[raw],score=float(scores[win]),unguarded=float(scores[raw]),
                source=sha(folder/'轨迹.csv'),search=sha(folder/'搜索.csv'))


def run(inputs,old,root,stage):
    train=stage=='train'
    require(train or stage=='review','stage')
    dev=root/'开发'
    settings=dict(modes=list(MODES),train=list(TRAIN),review=list(REVIEW),horizons=[100,200],
        weights=list(WEIGHTS),guard=list(GUARD),reference=sha(old/'design.json'),index=sha(old/'轨迹.csv'),
        code=version(),plan=sha(WORK/'plan.md'),extension=sha(WORK/'stage2.md'),mujoco=mj.__version__,numpy=np.__version__)
    if train:
        root.mkdir()
        write(root/'设计.json',settings)
        dest=dev
    else:
        frozen=load(root/'冻结.json')
        require(load(root/'设计.json')==settings and frozen['config']==sha(root/'设计.json') and
            frozen['source']==sha(dev/'轨迹.csv') and frozen['search']==sha(dev/'搜索.csv'),'not frozen')
        dest=root/'复验'
    dest.mkdir()
    jobs=[(inputs,old,dest,n,j) for n in (TRAIN if train else REVIEW) for j in range(2 if n.startswith('D') else 1)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        index=list(pool.map(trial,jobs))
    require(sum(x['n'] for x in index)==(169 if train else 161),'window count')
    csv_out(dest/'轨迹.csv',index)
    if train:
        best=select(dest)
        write(root/'冻结.json',dict(config=sha(root/'设计.json'),**best))
        print(best)


if __name__=='__main__':
    *inputs,old,out,mode=sys.argv[1:]
    run(tuple(map(Path,inputs)),Path(old),Path(out),mode)
