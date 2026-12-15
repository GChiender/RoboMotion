"""Counterfactual actuator playback. Offline MuJoCo, without feedback injection."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from s2r_passage import resistance as r
from .study import HERE,sha,require,write
from .audit import save
ARMS=('sr9','legs','wheels','real','real_loss')
DT=500000


def reorder(source,axis):
    if len(set(axis))!=len(axis) or len(axis)!=len(source) or set(source)!=set(axis):
        raise ValueError('joint identity')
    return [list(source).index(i) for i in axis]


def indices(src,q,delay):
    ix=np.searchsorted(src,q[:,None]-delay*DT,'right')-1
    if ix.min()<0 or ix.max()>=len(src)-1 or np.any(np.diff(src)<=0) or np.any(np.diff(q)<=0):
        raise ValueError('uncovered or unordered time')
    if np.max(np.diff(src[ix.min():ix.max()+2]))>4_000_000:
        raise ValueError('dropout')
    return ix


def playback(engine,raw,old,arm,axis):
    t=old['board']
    require(arm in ARMS and np.all(np.diff(t)==40*DT) and
            list(axis)==list(old['order'])==list(engine.actor.driver.walk.names),'clock or order')
    ticks=t[0]+np.arange(len(t)*40)*DT
    delay=engine.delay[:,0]
    times=raw['raw_target_send_ns']
    ix=indices(times,ticks,delay)
    idx=reorder(raw['joint_names'],axis)
    drive=raw['raw_target'][ix,idx,:6]
    origin=np.concatenate([engine.world.previous[None],old['mit']])
    prev=1+(np.arange(len(ticks))[:,None]-delay-3)//20
    model=origin[prev,np.arange(16)]
    require(np.isfinite(drive).all() and np.all(drive[:,:,3:5]>=0) and
        np.all(drive[:,:,5]>0) and min(prev.ravel())>=0,'invalid command')
    wheels=np.array([n.endswith('_foot_joint') for n in axis])
    require(wheels.sum()==4 and all(wheels[-4:]),'wheel order')
    use={'sr9':np.zeros(16,bool),'legs':~wheels,'wheels':wheels}.get(arm,np.ones(16,bool))
    drive[:,~use]=model[:,~use]
    change=np.any(drive[1:]!=drive[:-1],axis=(1,2))
    cuts=np.union1d(np.arange(0,len(ticks)+1,40),1+np.flatnonzero(change))
    trace=[]
    for a,b in zip(cuts,cuts[1:]):
        if a%40==0:trace.append(r.record(engine))
        engine._advance(drive[a],int(b-a))
    states=np.asarray(trace)
    if arm=='sr9':np.testing.assert_array_equal(states,old['states'])
    return states,ticks[cuts[:-1]],drive[cuts[:-1]],int(np.diff(times[ix.min():ix.max()+2]).max())


def compute(args):
    folder,key,arm=args
    raw,z,anchor,windows,lag,old=r.INPUT[key]
    t=old['board']
    axis=z['axis_names']
    slot=int(arm=='real_loss')
    engine=r.engine(dict(cmd_board_ns=raw['cmd_t'],cmd=raw['cmd']),t,lag,z['params'],slot,axis)
    states,edges,targets,gap=playback(engine,raw,old,arm,axis)
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(states[:,4]**2+states[:,5]**2),-1.,1.)))
    warnings=sum(x.number for x in engine.world.data.warning)
    valid=bool(np.all(np.isfinite(states)) and tilt.max()<45 and not warnings)
    path=folder/f'{key}_{arm}.npz'
    with path.open('xb') as f:np.savez_compressed(f,states=states,board=t,edge_ns=edges,targets=targets,
            order=axis,delay_ticks=engine.delay[:,0])
    doc=dict(series=key,arm=arm,valid=int(valid),peak_deg=float(tilt.max()),warnings=int(warnings),
        frames=len(t),max_gap_ns=gap,loss=r.GRID[slot][0],trace=sha(path))
    print(key,arm,valid,flush=True)
    rows=[]
    if valid:
        for x in r.score(key,raw,t,states,axis,anchor,windows):
            rows.append(dict(**doc,**x,within=int(x['leg_max']<=.02 and x['wheel_max']<=.15 and x['gyro_max']<=.05)))
    return doc,rows


def main(folder,n):
    folder.mkdir()
    keys=[k for batch in r.SETS.values() for k in batch]
    write(folder/'配置.json',dict(script=sha(Path(__file__)),baseline=sha(Path(r.__file__)),
         plan=sha(HERE/'力矩计划.md'),reference={k:sha(r.P/(k+'.npz')) for k in keys},arms=list(ARMS)))
    r.setup(keys)
    with ProcessPoolExecutor(n) as pool:
        docs,rows=zip(*pool.map(compute,[(folder,k,a) for k in keys for a in ARMS]))
    save(folder,'积分',docs)
    save(folder,'比较',sum(rows,[]))


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
