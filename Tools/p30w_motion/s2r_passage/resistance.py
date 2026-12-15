"""Offline SR9 parameter contrast with constant conditions, from first command through long holds."""
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import sys,csv,json,math
import numpy as np
import mujoco as mj
from s2r_jointloop import phase
from s2r_passage.ground_raw import D,MS,sha,require,source,baseline,labels,NAMES,PINS,TASK
from s2r_passage.ground_math import rotation,span
from s2r_passage.ground_sim import record
from .study import HERE,write,load
from s2r_vantage.audit import save

GRID=((0.,0.,100.,0),(.25,0.,100.,0),(.75,0.,100.,0),(1.5,0.,100.,0),
      (0.,.018,100.,0),(1.5,.018,100.,0),(0.,0.,3.,0),(1.5,.018,3.,0),
      (0.,0.,100.,2),(1.5,0.,100.,2))
SETS={'开发':('CL2','CR1','D1'),'复查':('CL3','CR2','D2')}
P=TASK/'正式'
PLAN=HERE/'余转计划.md'


def bounds(k):
    if type(k)!=int or k not in range(len(GRID)):raise ValueError('slot')
    return GRID[k]


def choose(rows):
    order={(k,s) for s in ('CL2','CR1') for k in range(10)}
    ix={(r['slot'],r['series']):r for r in rows}
    require(len(rows)==len(ix) and set(ix)==order,'development split')
    values=[]
    for k in range(10):
        pair=[ix[k,s] for s in ('CL2','CR1')]
        if all(v['valid'] and math.isfinite(v['long_deg']) for v in pair):
            values.append((sum(abs(r['long_deg']) for r in pair)/2,k))
    require(bool(values),'nothing valid')
    return min(values)[1]


def engine(inputs,t,lag,params,slot,axis):
    orig=phase.alter
    def install(m,p):
        orig(m,p)
        if m.opt.timestep==.001:return  # parameter template, never integrated
        ids=[m.joint(n).dofadr[0] for n in axis[-4:]]
        require(all(n.endswith('_foot_joint') for n in axis[-4:]) and
            np.all(m.dof_frictionloss[ids]==0) and np.all(m.dof_armature[ids]==0) and
            m.opt.noslip_iterations==0 and m.opt.impratio==100 and m.opt.timestep==.0005,'basis')
        if slot:
            loss,arm,ratio,iterations=bounds(slot)
            m.dof_frictionloss[ids]=loss
            m.dof_armature[ids]=arm
            m.opt.impratio=ratio
            m.opt.noslip_iterations=iterations
            mj.mj_setConst(m,mj.MjData(m))
    with patch.object(phase,'alter',install):
        actor=phase.independent(inputs,t,lag,params)
    m=actor.world.model
    ids=actor.world.vi[-4:]
    f,a,r,n=bounds(slot)
    require(m.opt.timestep==.0005 and m.opt.impratio==r and m.opt.noslip_iterations==n and
        np.all(m.dof_frictionloss[ids]==f) and np.all(m.dof_armature[ids]==a),"runtime model")
    return actor


def score(key,raw,t,states,axis,anchor,windows):
    jt=raw['send_ns'];it=raw['raw_imu_send_ns'];imu=raw['raw_imu']
    order=[list(axis).index(n) for n in NAMES]
    comp=phase.project(states,order)
    jq=t.searchsorted(anchor)
    rows=[]
    def heading(q):
        x,y,z,w=q.T
        return np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)))
    for name,a,b in windows:
        span(jt,a,b,4*MS);span(it,a,b,10*MS)
        ix=np.flatnonzero((t>=a)&(t<=b))
        ji=jt.searchsorted(t[ix],'right')-1
        ii=it.searchsorted(t[ix],'right')-1
        require(len(ix)>0 and ji[0]>=0 and ii[0]>=0,'native time')
        truth=rotation(it,imu[:,6:10],a,b)
        predicted=rotation(t,states[:,[4,5,6,3]],a,b)
        path=heading(states[ix][:,[4,5,6,3]])-heading(imu[ii,6:10])
        err=np.column_stack([comp[ix]-raw['pose'][ji],states[ix,7:10]-imu[ii,3:6]])
        rmse=np.sqrt(np.mean(err**2,axis=0))
        rows.append(dict(period=name,n=len(ix),real_deg=truth,pred_deg=predicted,error_deg=predicted-truth,
            path_rmse_deg=float(np.sqrt(np.mean((path-path[0])**2))),leg_max=max(rmse[phase.LEGS]),
            wheel_max=max(rmse[phase.WHEELS]),gyro_max=max(rmse[16:]),
            **dict(zip([*NAMES,'wx','wy','wz'],rmse,strict=True))))
    return rows


def run(task):
    out,key,slot=task
    ctx=INPUT[key]
    raw,z,anchor,windows,lag,old=ctx
    t=old['board']
    cmd=dict(cmd_board_ns=raw['cmd_t'],cmd=raw['cmd'])
    eng=engine(cmd,t,lag,z['params'],slot,z['axis_names'])
    states=[]
    for _ in t:
        states.append(record(eng))
        eng.step(None)
    states=np.asarray(states)
    mit=np.array(eng.targets)
    if not slot:
        np.testing.assert_array_equal(states,old['states'])
        np.testing.assert_array_equal(mit,old['mit'])
    peak=float(np.max(np.rad2deg(np.arccos(np.clip(1-2*(states[:,4]**2+states[:,5]**2),-1,1)))))
    warn=sum(int(x.number) for x in eng.world.data.warning)
    valid=bool(np.isfinite(states).all() and np.isfinite(mit).all() and peak<45. and not warn)
    path=out/f'{key}_{slot}.npz'
    with path.open('xb') as f:np.savez_compressed(f,states=states,mit=mit,board=t,order=z['axis_names'])
    r=dict(series=key,slot=slot,valid=valid,warnings=warn,peak_deg=peak,steps=len(states),targets=len(mit),
        loss=GRID[slot][0],arm=GRID[slot][1],ratio=GRID[slot][2],iters=GRID[slot][3],trace=sha(path))
    values=score(key,raw,t,states,z['axis_names'],anchor,windows) if valid else []
    print(key,slot,valid,len(states),flush=True)
    return r,[dict(**r,**v) for v in values]


def setup(keys):
    global INPUT
    INPUT={}
    meta=D/'原厂策略闭环/跨速接触01/跨速积分/design.json'
    require(sha(meta)==PINS[meta],'delay')
    lag=load(meta)['lag']
    records=list(csv.DictReader((P/'板时.csv').open(encoding='utf-8-sig')))
    for key in keys:
        raw=source('D' if key[0]=='D' else key)
        z=baseline(key,raw)
        with np.load(P/(key+'.npz')) as tmp:old=dict(tmp)
        t=old['board']
        times=labels(raw,key)
        anchor=max(times.values())
        windows=[('drive',int(t[0]),int(anchor))]
        for e,a in times.items():
            for label,i,j in [('exit',0,500),('hold',500,2500),('long',500,5500)]:
                r,=[v for v in records if v['event']==e and v['phase']==label]
                if r['status']=='ok' and r['sim']:windows.append((e+'_'+label,int(a)+i*MS,int(a)+j*MS))
        INPUT[key]=raw,z,anchor,windows,lag,old
        print('inputs',key,[n for n,_,_ in windows],flush=True)


def launch(root,stage):
    keys=SETS[stage]
    folder=root/stage
    folder.mkdir(parents=True)
    proof=dict(script=sha(Path(__file__)),plan=sha(PLAN),inputs=sha(P/'板时.csv'),grid=list(map(list,GRID)))
    if stage=='复查':
        frozen=load(root/'冻结.json')
        require(frozen['proof']==proof and frozen['dev']==sha(root/'开发/比较.csv'),'unfrozen')
    setup(keys)
    todo=[(folder,s,k) for k in range(10) for s in keys]
    with ProcessPoolExecutor(4) as pool:results=list(pool.map(run,todo))
    meta,blocks=zip(*results)
    rows=sum(blocks,[])
    save(folder,'记录',meta);save(folder,'比较',rows)
    if stage=='开发':
        for_rank=[]
        for r in meta:
            if r['series'] not in ('CL2','CR1'):continue
            hit=[x for x in rows if x['series']==r['series'] and x['slot']==r['slot'] and x['period'].endswith('_long')]
            for_rank.append(dict(**r,long_deg=hit[0]['error_deg'] if r['valid'] else None))
        write(root/'冻结.json',dict(proof=proof,slot=choose(for_rank),dev=sha(folder/'比较.csv')))


if __name__=='__main__':
    for stage in SETS:launch(Path(sys.argv[1]),stage)
