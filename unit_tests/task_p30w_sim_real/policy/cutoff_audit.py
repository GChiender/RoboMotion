"""Offline test of locomotion mode markers in P30W development clips. No robot I/O."""
from collections import Counter
from functools import lru_cache
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'Workspace/RoboDog/实验'
SESSION=ROOT/'P30W_运动采集/步控_20261212T022002_376950376Z'
SOURCE=SESSION/'离线仿真/跨场同指令验证_01'
DEST=SOURCE/'策略与实机指令复核/小角度核验'
CONFIG=ROOT/('P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_policy/'
             'robot/P30W/C0/HW0D3/locomotion/default/locomotion.yaml')
RKG=Path('/opt/ros/humble/lib/x86_64-linux-gnu/libruckig.so')
CFG=yaml.safe_load(CONFIG.read_bytes())['velocity_command']
MS=1_000_000
LEGS=np.arange(16)%4!=3
WHEELS=~LEGS


def signature(x):
    """Return 0 for stand, 1 for walk, -1 for a different/unknown command pattern."""
    if x.shape!=(len(x),16,7) or not np.isfinite(x).all():
        raise ValueError('invalid MIT fields')
    legs=x[:,LEGS]
    wheels=x[:,WHEELS]
    base=((legs[:,:,1:5]==[0,0,80,9]).all(axis=(1,2))
          & (wheels[:,:,[0,3,5]]==[0,0,60]).all(axis=(1,2)))
    stand=base & (legs[:,:,5]==150).all(1) & (wheels[:,:,4]==5).all(1) & (wheels[:,:,1]==0).all(1)
    walk=base & (wheels[:,:,2]==0).all(1) & (legs[:,:,5]==110).all(1) & (wheels[:,:,4]==3).all(1)
    return np.select([stand,walk],[0,1],default=-1)


def span(t,h,x,a,b):
    """Half-open count, adjacent samples required for continuity at both margins."""
    if len(t)!=len(h) or len(t)!=len(x) or b<=a:
        raise ValueError('invalid timing window')
    l,r=t.searchsorted([a,b])
    flag=signature(x[l:r])
    result=dict(n=len(flag),stand=int((flag==0).sum()),walk=int((flag==1).sum()),
                unknown=int((flag<0).sum()),covered=False)
    if not 0<l<r<len(t):
        return result
    dt=np.diff(t[l-1:r+1])
    dh=np.diff(h[l-1:r+1])
    heart=x[l-1:r+1,:,6]
    continuous=((heart==heart[:,:1]).all() and ((heart>=0)&(heart<200)&(heart%1==0)).all()
                and (np.diff(heart[:,0])%200==1).all())
    result.update(max_dt_ms=float(dt.max()/MS),max_dh_ms=float(dh.max()/MS),
                  heart=bool(continuous),covered=bool(continuous and dt.min()>0 and dt.max()<=4*MS
                                                     and dh.min()>=0 and dh.max()<=20*MS))
    return result


BRIDGE=r"""
#include <ruckig/ruckig.hpp>
extern "C" int smooth(int n, const double *inp, double *dest, const double *acc, const double *jerk, int sync) {
    ruckig::Ruckig<3> otg(0.01);
    ruckig::InputParameter<3> in;
    ruckig::OutputParameter<3> out;
    in.control_interface=ruckig::ControlInterface::Velocity;
    in.synchronization=sync?ruckig::Synchronization::Time:ruckig::Synchronization::None;
    for (int j=0;j<3;j++) {
        in.current_position[j]=0;
        in.target_position[j]=0;
        in.max_velocity[j]=4;
        in.max_acceleration[j]=acc[j];
        in.max_jerk[j]=jerk[j];
    }
    for (int i=0;i<n;i++) {
        for(int j=0;j<3;j++) in.target_velocity[j]=inp[i*3+j];
        if (otg.update(in,out)<0) return -1;
        for(int j=0;j<3;j++) dest[i*3+j]=out.new_velocity[j];
        out.pass_to_input(in);
    }
    return 0;
}
"""


@lru_cache(maxsize=1)
def bridge():
    with tempfile.TemporaryDirectory(dir=HERE.parent/'evidence') as temp:
        path=Path(temp)/'bridge.so'
        subprocess.run(['/usr/bin/g++','-std=c++17','-fPIC','-shared','-O1','-I/opt/ros/humble/include',
                        '-x','c++','-','-x','none','-o',str(path),str(RKG),'-Wl,-rpath,'+str(RKG.parent)],
                       input=BRIDGE.encode(),check=True,env={**os.environ,'TMPDIR':temp})
        fn=ctypes.CDLL(str(path)).smooth
    array=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,array,array,array,array,ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn


def scaled(v):
    y=np.array(v,dtype=float,copy=True,order='C')
    if y.shape!=(len(y),3) or not np.isfinite(y).all():
        raise ValueError('bad SE2 input')
    y[:,0]*=np.where(y[:,0]>=0,CFG['velocity_x_forward_scale'],CFG['velocity_x_backward_scale'])
    y[:,1]*=CFG['velocity_y_scale']
    y[:,2]*=CFG['velocity_yaw_scale']
    return y


def smooth(v,sync=True):
    x=scaled(v)
    y=np.empty_like(x)
    acc=np.array(CFG['max_acceleration'],float)
    jerk=np.array(CFG['max_jerk'],float)
    if acc.shape!=(3,) or jerk.shape!=(3,):
        raise ValueError('smoothing configuration')
    if bridge()(len(x),x,y,acc,jerk,int(sync)) or not np.isfinite(y).all():
        raise ValueError('smoothing failed')
    return y


def rules(v):
    line=CFG['cutoff_value']
    squares=v**2
    return dict(norm2=squares.sum(1)>line, yaw2=squares[:,2]>line, max2=squares.max(1)>line,
                magnitude=np.sqrt(squares.sum(1))>line)

def clock(t,x,ct):
    """Use first observed policy update for phase, never fit to a locomotion switch."""
    mode=signature(x)
    changed=np.any(x[1:,:,:6]!=x[:-1,:,:6],axis=(1,2))
    hit=np.flatnonzero(changed & (mode[1:]==0) & (mode[:-1]==0) & (t[1:]>=ct[0]))
    if not len(hit):
        raise ValueError('need a prior stable mode')
    ticks=np.arange(t[hit[0]+1],min(t[-1],ct[-1]),10*MS,dtype=np.int64)
    return ticks,ct.searchsorted(ticks,side='right')-1


def edges(modes):
    return np.flatnonzero((modes[:-1]>=0)&(modes[1:]>=0)&(modes[1:]!=modes[:-1]))+1


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


SMALL='原地左转5度_001'
CLIPS={SMALL:[430,431],'左横移_002':[159,160],'右横移_001':[160,161],
       '左横移_003':[161],'右横移_002':[162],'左横移_004':[162],
       '右横移_003':[165,166,167],'左横移_005':[167,168],
       '前进_001':[168],'原地左旋_001':[180,181,182],'原地右旋_001':[183,184]}


def streams(name):
    sys.path.insert(0,str(HERE.parents[2]/'Tools/p30w_motion'))
    from prepare import packets,NAMES,TARGET
    sys.path.pop(0)
    base=SESSION/'分动作数据'/name if name!=SMALL else SESSION/'自动补录'/name/'data'
    ctl=base/'manifest.json'
    aux=base/'raw.jsonl.gz'
    manifest=json.loads(ctl.read_bytes())
    require(name==manifest['name'] and str(SESSION)==manifest['session'] and
            str(SESSION/'定向遥测实录')==manifest['telemetry_source'],'clip metadata')
    require([x.endswith('_foot_joint') for x in NAMES]==WHEELS.tolist()
            and list(TARGET)=='position velocity effort stiffness damping max_effort heart'.split(),
            'schema')
    lo,hi=manifest['start_ns'],manifest['end_ns']
    paths=[SESSION/'raw'/f'{k:06d}.jsonl.gz' for k in CLIPS[name]]
    files=[*paths,aux,ctl,base/'缺口.jsonl',SESSION/'session.json']
    if name==SMALL:
        files+=[base/'arbitrated_se2.jsonl.gz',base/'export.json',base.parent/'trial.json']
    pins={str(p.relative_to(SESSION)):sha(p) for p in files}
    t,h,x=map(np.asarray,zip(*[(t,m,x) for k,(t,_,m,x) in packets([aux],lo,hi,{},Counter())
                               if k=='target']))
    require(len(t)==manifest['telemetry_counts']['latentos/joint_command_mit'],'MIT count')
    primary=list(packets(paths,lo-150*MS,hi+150*MS,{},Counter()))
    mt,mx=map(np.asarray,zip(*[(t,x) for k,(t,_,m,x) in primary if k=='target']))
    ct,ch,v=map(np.asarray,zip(*[(t,m,x) for k,(t,_,m,x) in primary if k=='cmd' and lo<=m<hi]))
    require(all((np.diff(a)>0).all() for a in (t,mt,ct)),'board clock nonmonotonic')
    ix=mt.searchsorted(t)
    require((ix<len(mt)).all() and np.array_equal(mt[ix],t) and np.array_equal(mx[ix],x),
            'primary and directional MIT disagree')
    require(len(ct)>1 and ct[0]-t[0]<100*MS and t[-1]-ct[-1]<100*MS,'missing SE2 boundary')
    if name==SMALL:
        data=[json.loads(row) for row in gzip.open(base/'arbitrated_se2.jsonl.gz')]
        require(np.array_equal(ct,[k['send_time_ns'] for k in data])
                and np.array_equal(ch,[k['host_mono_ns'] for k in data])
                and np.array_equal(v,[[k['x'],k['y'],k['yaw']] for k in data]),'archived SE2 mismatch')
        require(sha(aux)=='9ae288d30bacc6e523d6fdb663729d037d7a2f926ee571be4eb1294abe488925','small turn hash')
    require(pins=={str(p.relative_to(SESSION)):sha(p) for p in files},'input changed')
    return t,h,x,ct,ch,v,manifest,pins


def comparison(t,mode,ticks,pred):
    events=edges(mode)
    it=edges(pred)
    # Never select by nearest timestamp when there are missing or extra switches.
    complete=len(events)==len(it) and np.array_equal(mode[events],pred[it])
    return dict(time_ns=ticks[it].tolist(),to_walk=pred[it].tolist(),
                same_sequence=complete,
                delta_ms=((ticks[it]-t[events])/MS).tolist() if complete else None)


def audit(name):
    t,h,x,ct,ch,v,mf,pins=streams(name)
    mode=signature(x)
    ticks,selected=clock(t,x,ct)
    he=x[:,:,6]
    heart=(np.all(he==he[:,:1]) and np.all((he>=0)&(he<200)&(he%1==0)) and
           np.all(np.diff(he[:,0])%200==1))
    ff=np.abs(x[mode==0][:,WHEELS,2])
    hits=edges(mode)
    mit_gaps=np.flatnonzero((np.diff(t)>4*MS)|(np.diff(h)>20*MS))
    ref=dict(clip=name,archive=mf['status'],archive_issues=mf['issues'],
             mit_count=len(t),se2_count=len(ct),stand=int((mode==0).sum()),
             walk=int((mode==1).sum()),unknown=int((mode<0).sum()),
             nonzero_stand_wheel_effort=int((ff!=0).any(axis=1).sum()),peak_stand_effort_nm=float(ff.max()),
             mit_gaps=t[mit_gaps].tolist(),heart=bool(heart),sha256=pins,
             max_se2_board_ms=float(np.diff(ct).max()/MS),max_se2_host_ms=float(np.diff(ch).max()/MS),
             max_mit_board_ms=float(np.diff(t).max()/MS),max_mit_host_ms=float(np.diff(h).max()/MS),
             first_tick_ns=int(ticks[0]),last_tick_ns=int(ticks[-1]),
             first_se2_ns=int(ct[0]),last_se2_ns=int(ct[-1]),
             switches_ns=t[hits].tolist(),to_walk=mode[hits].tolist(),predictions={})
    ref['mit_se2_continuous']=bool(heart and not len(mit_gaps) and ref['max_se2_board_ms']<=100
                                  and ref['max_se2_host_ms']<=100)
    require(np.all(t[hits]>=ticks[0]) and np.all(t[hits]<=ticks[-1]),'unbounded switch')
    starts=np.flatnonzero((v!=0).any(1)&(ct>=ticks[0]))
    if len(starts):
        ref['first_nonzero_ns']=int(ct[starts[0]])
        ref['first_nonzero_velocity']=v[starts[0]].tolist()
        ref['start_to_walk_ms']=float((t[hits[0]]-ct[starts[0]])/MS) if len(hits) else None
    require(not np.any(v[selected[0]]),'unknown initial command')
    for shift in (0,2):
        take=ct.searchsorted(ticks-shift*MS,side='right')-1
        keep=take>=0
        grid,idx=ticks[keep],take[keep]
        command=v[idx]
        sig=smooth(command)
        cand=rules(sig)
        cand['unsmoothed2']=rules(scaled(command))['norm2']
        cand['independent2']=rules(smooth(command,sync=False))['norm2']
        ref['predictions'][str(shift)]={k:comparison(t,mode,grid,pred) for k,pred in cand.items()}
        ref['predictions'][str(shift)]['switch_inputs']=[]
        for i in hits:
            k=int(np.argmin(np.abs(grid-t[i])))
            a=sig[k-1:k+1]
            ref['predictions'][str(shift)]['switch_inputs'].append(dict(
                tick_ns=int(grid[k]),prev=a[0].tolist(),current=a[1].tolist(),
                norm2=np.sum(a*a,axis=1).tolist(),max2=np.max(a*a,axis=1).tolist(),
                latest_se2_age_ms=float((grid[k]-ct[idx[k]])/MS)))
    spans=[]
    # Hold bouts are descriptive only, with at least 400 ms of constant command first.
    ix=np.r_[0,np.flatnonzero(np.diff(v,axis=0).any(1))+1,len(ct)-1]
    for i,j in zip(ix[:-1],ix[1:]):
        a,b=int(ct[i]),int(ct[j])
        if b-a<450*MS or a<ticks[0] or not v[i].any():
            continue
        spans.append(dict(start_ns=a,stop_ns=b,velocity=v[i].tolist(),scaled=scaled(v[i:i+1])[0].tolist(),
                          after_400ms=span(t,h,x,a+400*MS,b)))
    ref['constant_intervals']=spans
    if name==SMALL:
        ids=np.flatnonzero((v!=0).any(1))
        require(len(ids) and (np.diff(ids)==1).all() and ids[0]>0 and ids[-1]+1<len(ct)
                and np.all(v[ids]==v[ids[0]]) and (v[ids,0:2]==0).all(),'unexpected small command')
        a,b=int(ct[ids[0]]),int(ct[ids[-1]+1])
        active=(t>=a)&(t<b)
        low=span(t,h,x,a,b)
        hz=np.max(abs(x[active][:,WHEELS,1]))
        ref['small']=dict(start_ns=a,stop_ns=b,duration_ms=(b-a)/MS,n_se2=len(ids),
                          yaw=float(v[ids[0],2]),scaled_yaw=float(scaled(v[ids])[0,2]),
                          mit=low,peak_wheel_velocity_command=float(hz),
                          before_after_400ms=span(t,h,x,a-400*MS,b+400*MS))
        trial=json.loads((SESSION/'自动补录'/SMALL/'trial.json').read_bytes())
        ref['trial_status']=trial['execution_status']
        ref['trial_reason']=trial['reason']
    return ref


def records():
    session=json.loads((SESSION/'session.json').read_bytes())
    require(session['capture_id']=='2de55b108fce4a01a1c92836c11f00aa' and session['source_kind']=='real'
            and session['device']=='P30W-C0-HW0D3','unexpected session')
    require(sha(CONFIG)=='1d53b7499271766e902f9395bba7d88341e04b21cff683899ac21f307da53e92','config')
    rows={}
    for name in CLIPS:
        r=rows[name]=audit(name)
        vals=[r['predictions'][str(k)]['norm2']['delta_ms'] for k in (0,2)]
        print(name,r['mit_count'],r['mit_se2_continuous'],r['nonzero_stand_wheel_effort'],
              [None if a is None else np.round(a,3).tolist() for a in vals],flush=True)
    return dict(clips=rows,code=sha(Path(__file__)),manifest=dict(config=sha(CONFIG),library=sha(RKG)),
                config=CFG,session=session['capture_id'],independent_validation=False)


def main():
    import argparse
    import csv
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEST)
    out=p.parse_args().out
    require(out.parent.resolve()==DEST.parent and not out.exists(),'use a new offline output folder')
    data=records()
    out.mkdir(mode=0o700)
    lines=[]
    for r in data['clips'].values():
        for delay,policies in r['predictions'].items():
            for method,pred in policies.items():
                if method=='switch_inputs':
                    continue
                delta=pred['delta_ms']
                lines.append([r['clip'],r['archive'],int(r['mit_se2_continuous']),delay,method,
                              len(r['switches_ns']),len(pred['time_ns']),int(pred['same_sequence']),
                              None if delta is None else sum(abs(x)<=2 for x in delta),
                              None if not delta else max(abs(x) for x in delta)])
    path=out/'阈值对照.csv'
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['片段','原归档状态','MIT与SE2连续','取样提前_ms','候选','观测边沿','预测边沿',
                         '边沿顺序与数量一致','同序且时差不超2ms条数','同序最大绝对时差_ms'])
        writer.writerows(lines)
    data['table_sha256']=sha(path)
    with (out/'cutoff.json').open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    print(out)


if __name__=='__main__':
    main()
