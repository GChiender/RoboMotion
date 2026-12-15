"""Offline contract audit of P30W default stand.onnx during four old C turns."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'interactive'),str(HERE.parent)]
from admission import check_imu,check_heart
from policy_input import DEFAULT,ort,yaml

SRC=Path.home()/'Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01'
BASE=SRC/'策略与实机指令复核'
DEST=BASE/'站姿核验'
TRIALS=['原地右转60度_001','原地右转60度_002','原地左转60度_002','原地左转60度_003']
HASHES={'stand.onnx':'8b74548ebbaf83c281b6e4ff0071e012230828b324fdcaacc4cf1324431a68cb',
        'stand.yaml':'ecb31845b7f8ed5941f1d98968305125dd7c8f4f81d0bcd78096ce5d7868786a',
        'locomotion.yaml':'1d53b7499271766e902f9395bba7d88341e04b21cff683899ac21f307da53e92'}
LEG=np.arange(16)%4!=3
MS=1_000_000


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def command(stamp,begin,end,speed):
    """Restricted to an isolated 0.18 rad/s step. First update after edge counts as 10 ms."""
    require(end-begin>200*MS and np.isclose(abs(speed),.18,rtol=0,atol=1e-7),'unsupported SE2 step')
    goal=abs(speed)*1.3
    t0=np.sqrt(goal/30.)
    def magnitude(edge):
        elapsed=np.maximum(0,stamp-edge)
        t=((elapsed+10*MS-1)//(10*MS))*.01
        return np.where(t<t0,15*t*t,goal-15*np.maximum(2*t0-t,0)**2)
    return np.sign(speed)*(magnitude(begin)-magnitude(end))


def modes(mit):
    """Boolean true for stand. Infer from all 16 measured command limits and gains."""
    require(mit.ndim==3 and mit.shape[1:]==(16,7) and np.isfinite(mit).all(),'incomplete MIT')
    stand=mit[:,0,5]==150
    require(np.all(mit[:,LEG,1:3]==0) and np.all(mit[:,~LEG,0]==0)
            and np.all(mit[:,~LEG,2]==0) and np.all(mit[stand][:,~LEG,1]==0),
            'nonzero command in inactive field')
    for is_stand,limit,kd in [(True,150,5),(False,110,3)]:
        expected=np.tile([[80,9,limit]]*3+[[0,kd,60]],(4,1))
        require(np.all(mit[stand==is_stand,:,3:6]==expected),'unknown mode signature')
    return stand


def packed(data,order):
    variants={'chronological':data,'reverse':data[:,::-1],'component':data.transpose(0,2,1)}
    return variants[order].reshape(len(data),225)


def frames(x,reset,*,seed=None,copy_first=False,zero_action=True):
    """Prepare one-step causal histories. Missing pre-record history is never scored."""
    a=x.copy()
    if reset:
        if zero_action:
            a[0,30:42]=0.
        if seed is None:
            seed=np.tile(a[0],(4,1)) if copy_first else np.zeros((4,45))
        a=np.vstack([seed,a])
    return np.lib.stride_tricks.sliding_window_view(a,5,axis=0).transpose(0,2,1)


def previous(t,ts,offset):
    idx=t.searchsorted(ts,side='left')-1-offset
    require(np.all(idx>=0) and np.all(t[idx]<ts),'missing past observation')
    return idx


def split(t,stand):
    """Return walking start and stand recovery in units of policy updates."""
    select=stand[t]
    switches=np.flatnonzero(np.diff(select))+1
    require(len(switches)==2 and select[0] and select[-1],'wrong transition count')
    target=10*np.ones(len(t)-1,dtype=int)
    target[switches-1]=np.diff(t)[switches-1]
    require(np.all(np.isin(target,[5,10])) and np.array_equal(target,np.diff(t)),'unsupported policy cadence')
    require(np.array_equal(t[switches],np.flatnonzero(np.diff(stand))+1),'missing mode edge')
    return switches.tolist()


def edges(t,vel):
    require(vel.shape==(len(t),3) and not np.any(vel[:,:2]) and not np.any(vel[[0,-1],2]),
            'expected stationary padding, no translation')
    ticks=np.flatnonzero(np.diff(vel[:,2]))+1
    require(len(ticks)==2 and 0<np.min(np.diff(t)) and np.max(np.diff(t))<=100*MS,
            'need one contiguous SE2 step')
    return int(t[ticks[0]]),int(t[ticks[1]]),float(vel[ticks[0],2])


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name):
    require(name in TRIALS,'unknown recording')
    native=SRC/'输入'/(name+'.npz')
    info=native.with_suffix('.json')
    se2=BASE/'仲裁核验'/(name+'.npz')
    meta=json.loads(info.read_bytes())
    sig={'metadata':sha(info),'native':sha(native),'se2':sha(se2)}
    require(sig['native']==meta['native_sha256'] and meta['trial']['name']==name
            and meta['trial']['device']=='P30W-C0-HW0D3'
            and meta['capture_id']=='2de55b108fce4a01a1c92836c11f00aa','wrong recording')
    with np.load(native,allow_pickle=False) as f, np.load(se2,allow_pickle=False) as g:
        w,z=dict(f),dict(g)
    names=[leg+'_'+joint+'_joint' for leg in ('FL','RL','FR','RR') for joint in ('hip','thigh','calf','foot')]
    require(w['joint_names'].tolist()==names and
            w['target_fields'].tolist()=='position velocity effort stiffness damping max_effort heart'.split()
            and w['imu_fields'].tolist()=='ax ay az wx wy wz qx qy qz qw'.split(),'field mismatch')
    for p,limit in [('',4),('raw_imu_',10),('raw_target_',4)]:
        dt=np.diff(w[p+'send_ns'])
        dh=np.diff(w[p+'mono_ns'])
        require(0<dt.min() and dt.max()<=limit*MS and 0<=dh.min() and dh.max()<=20*MS,'gap '+p)
    require(np.all(w['state_num']==4096) and not np.any(w['err_num']),'abnormal feedback')
    check_heart(w['raw_target'][:,:,6])
    check_imu(w['raw_imu_send_ns'],w['raw_imu'])
    require(np.max(abs(np.linalg.norm(w['raw_imu'][:,6:],axis=1)-1.))<.05,'quaternion')
    require(np.isfinite(w['q']).all() and np.isfinite(w['dq']).all(),'bad state')
    return w,z,meta,sig


def fields(w,t,cols,q0,imu_lag=0,state_lag=0):
    i=previous(w['raw_imu_send_ns'],t,imu_lag)
    j=previous(w['send_ns'],t,state_lag)
    imu=w['raw_imu'][i]
    x,y,z,r=imu[:,6:].T
    gravity=np.array([2*(y*r-x*z),-2*(x*r+y*z),2*(x*x+y*y)-1]).T
    return np.c_[imu[:,3:6]*.25,gravity,w['q'][j][:,cols]-q0,.05*w['dq'][j][:,cols]],i,j


def stats(error):
    return dict(n=len(error),rmse_rad=float(np.mean(error**2)**.5),
                max_abs_rad=float(np.max(abs(error))),over_1urad=int((np.max(abs(error),axis=1)>1e-6).sum()),
                axis_rmse_rad=np.sqrt(np.mean(error**2,axis=0)).tolist())


def audit(name):
    files={k:(DEFAULT/k).read_bytes() for k in HASHES}
    require({k:sha256(v).hexdigest() for k,v in files.items()}==HASHES,'configuration changed')
    cfg=yaml.safe_load(files['stand.yaml'])
    opts=ort.SessionOptions()
    opts.inter_op_num_threads=opts.intra_op_num_threads=1
    model=ort.InferenceSession(files['stand.onnx'],opts,providers=['CPUExecutionProvider'])
    q0=np.array(cfg['default_joint_pos'])
    def predict(f,layout='chronological'):
        inputs={'actor_obs':f[:,-1].astype(np.float32),'vae_obs':packed(f,layout).astype(np.float32)}
        action=model.run(['actions'],inputs)[0]
        require(np.isfinite(action).all() and np.max(abs(action))<100.,'invalid or clipped action')
        return q0+action*.25

    w,z,meta,sig=load(name)
    mit=w['raw_target']
    tick=np.flatnonzero(np.any(mit[1:,:,:6]!=mit[:-1,:,:6],axis=(1,2)))+1
    stand=modes(mit)
    a,b=split(tick,stand)
    require(a>=9 and len(tick)-b>=5,'short stand')
    row=np.r_[4:a,b:len(tick)]
    times=w['raw_target_send_ns'][tick]
    begin,end,speed=edges(z['send_ns'],z['velocity'])
    require(begin<times[a]<end<times[b] and np.sign(speed)==np.sign(meta['trial']['target']['relative_yaw_deg']),
            'inconsistent SE2 turn')
    cols=[w['joint_names'].tolist().index(n) for n in cfg['joint_names']]
    ref=mit[tick[row]][:,cols,0]
    vel=command(times,begin,end,speed)
    obs,i,j=fields(w,times,cols,q0)
    require(np.all(w['raw_imu_order'][i]<w['raw_target_order'][tick])
            and np.all(w['state_order'][j]<w['raw_target_order'][tick]),'late receipt')
    features=np.c_[obs,mit[tick-1][:,cols,0]-q0,np.zeros((len(times),2)),vel]
    def windows(data):
        return np.vstack([frames(data[:a],False),frames(data[b:],True)])

    f=windows(features)
    one=predict(f)
    recursive=[]
    for first,last in [(0,a-4),(a-4,len(row))]:
        hist=f[first].copy()
        for k in range(first,last):
            if k>first:
                hist[:-1]=hist[1:]
                hist[-1]=f[k,-1]
                hist[-1,30:42]=recursive[-1]-q0
            recursive.append(predict(hist[None])[0])
    recursive=np.array(recursive)
    first=ref[a-4:a+1]
    post=features[b:b+5]
    alts={'reset':frames(post,True),'copy_first':frames(post,True,copy_first=True),
          'last_walk_action':frames(post,True,zero_action=False)}
    carry=post.copy()
    carry[0,30:42]=features[a,30:42]
    alts['resume_stand']=frames(carry,True,seed=features[a-4:a],zero_action=False)
    counter={key:stats(predict(value)-first) for key,value in alts.items()}
    hypotheses={'reverse':stats(predict(f,'reverse')-ref),'component':stats(predict(f,'component')-ref)}
    for key,il,sl in [('imu_one_earlier',1,0),('state_one_earlier',0,1)]:
        alternate=features.copy()
        alternate[:,:30]=fields(w,times,cols,q0,il,sl)[0]
        hypotheses[key]=stats(predict(windows(alternate))-ref)
    for key,offset in [('minus10ms',-10),('plus10ms',10),('zero',None)]:
        alt=features.copy()
        alt[:,-1]=0. if offset is None else command(times+offset*MS,begin,end,speed)
        hypotheses[key]=stats(predict(windows(alt))-ref)
    phases=np.where(row>=b,'post','pre')
    phases=np.where((row<b)&(times[row]>begin),'ramp_on',phases)
    phases=np.where((row>=b)&(times[row]<end+260*MS),'ramp_off',phases)
    out=dict(trial=name,sha256=sig,run_uuid=meta['trial']['run_uuid'],execution=meta['trial']['execution_status'],
             axes=cfg['joint_names'],n=len(row),n_post=len(times)-b,skipped_initial=4,
             stand_packets=int(stand.sum()),total_packets=len(mit),speed=speed,begin_ns=begin,end_ns=end,
             walk_start_ns=int(times[a]),stand_resume_ns=int(times[b]),
             first_walk_after_ms=float((times[a]-begin)/MS),first_stand_after_ms=float((times[b]-end)/MS),
             switch_intervals_ms=[float((times[k]-times[k-1])/MS) for k in (a,b)],
             first_stand_yaw=float(vel[b]),one_step=stats(one-ref),recursive=stats(recursive-ref),
             post_first_five=counter,alternatives=hypotheses,
             phases={p:stats((one-ref)[phases==p]) for p in np.unique(phases).tolist()})
    arrays=dict(joint_names=np.array(cfg['joint_names']),target_ns=times[row],target_index=tick[row],
                state_ns=w['send_ns'][j[row]],imu_ns=w['raw_imu_send_ns'][i[row]],phase=phases,yaw=vel[row],
                observed_rad=ref,predicted_rad=one,recursive_rad=recursive)
    return out,arrays


def write(path,payload):
    with path.open('x',encoding='utf8') as f:
        json.dump(payload,f,allow_nan=False,ensure_ascii=False,indent=2)
        f.write('\n')


def record(out,name):
    report,arrays=audit(name)
    npz=out/(name+'.npz')
    with npz.open('xb') as f:
        np.savez_compressed(f,**arrays)
    report['curve_sha256']=sha(npz)
    write(out/(name+'.json'),report)
    print(name,report['n'],report['one_step']['max_abs_rad'],report['recursive']['max_abs_rad'])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['freeze','verify'])
    parser.add_argument('--out',type=Path,default=DEST)
    parser.add_argument('--digest')
    args=parser.parse_args()
    out=args.out.resolve()
    require(out.parent==BASE.resolve(),'use a new sibling output directory under SR11')
    frozen=out/'contract.json'
    contract=dict(code=sha(Path(__file__)),files=HASHES,ort=ort.__version__,numpy=np.__version__,
                  source='C historical',trial_order=TRIALS,mode='observed MIT limits',
                  reset='zero previous action and zero four prior frames',history='old-to-new, current included',
                  clock='ceil elapsed since SE2 board step onto 10 ms grid',
                  independent_validation=False,physical_transfer=False)
    if args.phase=='freeze':
        out.mkdir(exist_ok=False)
        dev=record(out,TRIALS[0])
        contract['development']=sha(out/(dev['trial']+'.json'))
        write(frozen,contract)
        print('sha256',sha(frozen))
        return
    require(sha(frozen)==args.digest,'untrusted contract')
    development=out/(TRIALS[0]+'.json')
    contract['development']=sha(development)
    require(contract==json.loads(frozen.read_bytes()),'code, development, model or runtime changed')
    dev=json.loads(development.read_bytes())
    require(sha(development.with_suffix('.npz'))==dev['curve_sha256'],'changed development output')
    reports=[dev]
    for name in TRIALS[1:]:
        try:
            reports.append(record(out,name))
        except ValueError as exc:
            print(name,'EXCLUDED',str(exc))
            write(out/(name+'.json'),dict(trial=name,excluded=str(exc)))
    require(len({v['run_uuid'] for v in reports})==len(reports),'duplicated recording')
    with (out/'站姿指令逐轴.csv').open('x',encoding='utf-8-sig',newline='') as f:
        table=csv.writer(f)
        table.writerow('试次 关节 有效策略帧 单步RMSE_rad 递推RMSE_rad'.split())
        for r in reports:
            for n,x,y in zip(r['axes'],r['one_step']['axis_rmse_rad'],r['recursive']['axis_rmse_rad'],strict=True):
                table.writerow([r['trial'],n,r['n'],x,y])
    write(out/'index.json',dict(contract_sha256=args.digest,n=len(reports),frames=sum(r['n'] for r in reports),
          files={p.name:sha(p) for p in out.iterdir() if p.is_file()},independent_validation=False))
    if len(reports)!=len(TRIALS):
        raise SystemExit(2)


if __name__=='__main__':
    main()
