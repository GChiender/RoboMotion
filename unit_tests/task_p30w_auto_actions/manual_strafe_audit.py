"""Offline old C session auditing. No transport or command path."""
import numpy as np
MS=1000000

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import bisect
import csv
import gzip
import hashlib
import io
import json
import sys

import yaml

HERE=Path(__file__).resolve().parent
LAB=Path.home()/'Workspace/RoboDog/实验'
SESSION=LAB/'P30W_运动采集/步控_20261212T022002_376950376Z'
OUT=HERE/'manual_strafe'
CONFIG=LAB/('P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_policy/'
            'robot/P30W/C0/HW0D3/locomotion/default/locomotion.yaml')
SDK=Path.home()/'.cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9'
sys.path.insert(0,str(SDK))
try:
    from latentos.codec import Se2VelocityCommandData,JointCommandMitData
finally:
    sys.path.pop(0)
SE2='latentos/mc/se2_velocity_command'
MIT='latentos/joint_command_mit'
LABELS=('uncovered','other','stand','walk')
NAMES=tuple(f'{s}横移_{i:03d}' for s,n in [('左',5),('右',3)] for i in range(1,n+1))
JOINTS=tuple(f'{leg}_{j}_joint' for leg in ('FL','RL','FR','RR') for j in ('hip','thigh','calf','foot'))
LEG=np.arange(16)%4!=3


def require(ok,message):
    if not ok:
        raise ValueError(message)


def counts(v,sign):
    require(v.shape==(len(v),3) and sign in (-1,1) and np.isfinite(v).all(),'invalid SE2')
    x,y,w=v.T
    active=y!=0
    extras=(x!=0)|(w!=0)
    masks=dict(y_nonzero=active,dominant=sign*y>0,reverse=sign*y<0,
               y_with_x=active&(x!=0),y_with_yaw=active&(w!=0),concurrent=active&extras,
               extra=~active&extras,x_forward=x>0,x_back=x<0,yaw_nonzero=w!=0,
               zero=~active&~extras)
    return {k:int(mask.sum()) for k,mask in masks.items()}


def delays(board,host,bmax,hmax):
    db=np.diff(board);dh=np.diff(host)
    require(len(board)==len(host) and len(board)>1 and (db>0).all() and (dh>=0).all(),'timestamp order')
    return (db>bmax*MS)|(dh>hmax*MS)


def held_during_walk(t,mt,flags):
    walk=mt[flags==1]
    ix=t.searchsorted(walk,'right')-1
    visible=np.zeros(len(t),bool)
    visible[ix[(ix>=0)&(walk-t[ix]<=100*MS)]]=True
    return visible

def match(t,mt,flags):
    j=mt.searchsorted(t,side='right')-1
    return np.where((j>=0)&(t-mt[j]<=4*MS),flags[j],-2)


def mode(x):
    return int(modes(x[None])[0])


def modes(x):
    require(x.shape==(len(x),16,6) and np.isfinite(x).all(),'MIT data')
    legs=x[:,LEG]
    wheels=x[:,~LEG]
    base=((legs[:,:,1:5]==[0,0,80,9]).all(axis=(1,2))
          &(wheels[:,:,[0,3,5]]==[0,0,60]).all(axis=(1,2)))
    stand=base&(legs[:,:,5]==150).all(1)&(wheels[:,:,4]==5).all(1)&(wheels[:,:,1]==0).all(1)
    walk=base&(legs[:,:,5]==110).all(1)&(wheels[:,:,4]==3).all(1)&(wheels[:,:,2]==0).all(1)
    return np.select([walk,stand],[1,0],default=-1)


def holds(t,v,mt,flags,good,bad=None):
    if bad is None:
        bad=np.diff(t)>100*MS
    change=np.any(np.diff(v,axis=0)!=0,axis=1)
    splits=np.r_[0,np.flatnonzero(change|bad)+1,len(t)]
    out=[]
    for a,b in zip(splits,splits[1:]):
        x,y,w=v[a]
        if x!=0 or y==0 or w!=0:
            continue
        end=t[b] if b<len(t) and not bad[b-1] else t[b-1]
        if end-t[a]<450*MS:
            continue
        left,right=mt.searchsorted([end-100*MS,end])
        label='unverified'
        if 0<left<right<len(mt) and good[left-1:right].all():
            window=flags[left:right]
            label='walk' if (window==1).all() else 'stand' if (window==0).all() else 'other_or_mixed'
        out.append(dict(y=float(y),start_board_ns=int(t[a]),end_board_ns=int(end),
                        duration_ms=float((end-t[a])/MS),tail_mode=label,tail_n=int(right-left)))
    return out


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    session=load(SESSION/'session.json')
    require(session['capture_id']=='2de55b108fce4a01a1c92836c11f00aa' and
            session['device']=='P30W-C0-HW0D3' and session['source_kind']=='real','session identity')
    names={p.parent.name for p in (SESSION/'分动作数据').glob('*横移*/manifest.json')}
    require(names==set(NAMES),'unexpected action list')
    files=sorted((SESSION/'raw').glob('*.jsonl.gz'))
    def first(p):
        with gzip.open(p,'rb') as f:
            return json.loads(f.readline())[1]
    starts=[first(p) for p in files]
    require(all(a<b for a,b in zip(starts,starts[1:])),'shards out of order')
    result={}
    for name in NAMES:
        manifest=SESSION/'分动作数据'/name/'manifest.json'
        m=load(manifest)
        a,b=m['start_ns'],m['end_ns']
        require(m['name']==name and a<b and m['time_basis']=='host_monotonic_ns_[start,end)'
                and m['session']==str(SESSION) and m['frame_imu_raw_root']==str(SESSION/'raw'),
                'bad action bounds')
        lo=bisect.bisect_right(starts,a)-1
        hi=bisect.bisect_left(starts,b)
        require(0<=lo<hi<len(files),'uncovered action')
        result[name]=(m,files[lo:hi])
    return result


def version(src):
    cfg=yaml.safe_load(CONFIG.read_bytes())['velocity_command']
    require(cfg['cutoff_enable'] and cfg['cutoff_mode']=='smoothed' and cfg['velocity_y_scale']==.4
            and cfg['cutoff_value']==.05 and cfg['velocity_smoother']=='ruckig','config changed')
    ref=[SESSION/'session.json',CONFIG,Path(__file__),SDK/'latentos/codec/JointCommandMitData.py',
         SDK/'latentos/codec/Se2VelocityCommandData.py']
    for name,(_,shards) in src.items():
        ref.extend([SESSION/'分动作数据'/name/'manifest.json',*shards])
    return dict(sha256={str(p):sha(p) for p in sorted(set(ref))},velocity_command=cfg,
                conditional_abs_y_cutoff=float(np.sqrt(cfg['cutoff_value'])/cfg['velocity_y_scale']),
                scope='old_C_manual_only',physical_transfer=False)


@lru_cache
def order(names):
    require(len(names)==16 and set(names)==set(JOINTS),'invalid MIT joint names')
    return [names.index(n) for n in JOINTS]


def decode(job):
    p,start,end=job
    rows=[];times=[];actions=[];seq=[]
    mit_token=MIT.encode()
    se2_token=SE2.encode()
    with gzip.open(p,'rb') as stream:
        for line_no,line in enumerate(stream,1):
            if mit_token not in line and se2_token not in line:
                continue
            _,host,topic,payload=json.loads(line)
            if not start<=host<end or topic not in (MIT,SE2):
                continue
            buf=io.BytesIO(bytes.fromhex(payload))
            cls=JointCommandMitData if topic==MIT else Se2VelocityCommandData
            z=cls.decode(buf)
            require(not buf.read(1) and z.schema_version==z.SCHEMA_VERSION and z.send_time_ns>0,
                    'bad packet')
            source=(z.send_time_ns,host,int(p.name.split('.')[0]),line_no)
            if topic==SE2:
                rows.append((*source,z.x,z.y,z.yaw))
            else:
                require(z.joint_num==16 and len(set(z.heart))==1 and 0<=z.heart[0]<200,'MIT sequence')
                times.append((*source,z.heart[0]))
                actions.append((z.position,z.velocity,z.effort,z.stiffness,z.damping,z.max_effort))
                seq.append(order(tuple(z.joint_name)))
    require(len(times)>0,'empty MIT shard')
    body=np.asarray(actions).transpose(0,2,1)
    x=body[np.arange(len(times))[:,None],np.asarray(seq)]
    return rows,np.column_stack((np.asarray(times,dtype=np.int64),modes(x)))


def read(name,source,pool):
    m,files=source
    jobs=[(f,m['start_ns'],m['end_ns']) for f in files]
    result=list(pool.map(decode,jobs))
    packets=[r for seq,_ in result for r in seq]
    return dict(se2=np.asarray([r[:4] for r in packets],dtype=np.int64),
                velocity=np.asarray([r[4:] for r in packets],dtype=float),
                mit=np.concatenate([mt for _,mt in result]))


def metrics(name,m,p):
    se2,mit,v=p['se2'],p['mit'],p['velocity']
    t,h=se2[:,:2].T
    mt,mh,_,_,beat,flags=mit.T
    sign=1 if name.startswith('左') else -1
    sig=match(t,mt,flags)
    a,b=m['start_ns'],m['end_ns']
    require(a<=min(h[0],mh[0]) and max(h[-1],mh[-1])<b,'wrong action window')
    x,y,w=v.T
    anomalies=[]
    intervals=[]
    gaps={}
    for key,times,hosts,board_cap,host_cap in [('se2',t,h,100,100),('mit',mt,mh,4,20)]:
        bad=delays(times,hosts,board_cap,host_cap)
        for basis,clock,cap in [('board',times,board_cap),('host',hosts,host_cap)]:
            steps=np.diff(clock)
            over=steps>cap*MS
            gaps[f'{key}_{basis}_max_ms']=float(steps.max()/MS)
            gaps[f'{key}_{basis}_gaps']=int(over.sum())
            for idx in np.flatnonzero(over):
                anomalies.append(dict(case=name,stream=key,basis=basis,
                    start_ns=int(clock[idx]),end_ns=int(clock[idx+1]),dt_ms=float(steps[idx]/MS)))
        gaps[key+'_first_margin_ms']=float((hosts[0]-a)/MS)
        gaps[key+'_last_margin_ms']=float((b-hosts[-1])/MS)
        intervals.append(bad)
    broken=np.diff(beat)%200!=1
    good=~(intervals[1]|broken)
    same=flags==1
    clean=holds(t,v,mt,flags,good,intervals[0])
    changes=np.flatnonzero(np.diff(flags)!=0)+1
    shifts=[]
    for idx in changes:
        j=t.searchsorted(mt[idx],'right')-1
        shifts.append(dict(case=name,board_ns=int(mt[idx]),elapsed_ms=float((mt[idx]-t[0])/MS),
                           from_mode=LABELS[flags[idx-1]+2],to_mode=LABELS[flags[idx]+2],
                           adjacent_valid=bool(good[idx-1]),se2_age_ms=float((mt[idx]-t[j])/MS) if j>=0 else None,
                           x=float(x[j]) if j>=0 else None,y=float(y[j]) if j>=0 else None,
                           yaw=float(w[j]) if j>=0 else None))
    walk=counts(v[sig==1],sign)
    overlap=held_during_walk(t,mt,flags)
    held=counts(v[overlap],sign)
    summary=dict(case=name,long_window=name=='左横移_001',status=m['status'],
                 duration_s=(b-a)/1e9,se2_packets=len(v),**counts(v,sign),
                 **{f'{k}_min':float(col.min()) for k,col in [('x',x),('y',y),('yaw',w)]},
                 **{f'{k}_max':float(col.max()) for k,col in [('x',x),('y',y),('yaw',w)]},
                 se2_during_walk=int((sig==1).sum()),walk_y_nonzero=walk['y_nonzero'],
                 walk_reverse=walk['reverse'],walk_concurrent=walk['concurrent'],
                 walk_extra=walk['extra'],held_y=held['y_nonzero'],
                 held_concurrent=held['concurrent'],held_reverse=held['reverse'],held_extra=held['extra'],
                 se2_mit_stale=int((sig==-2).sum()),
                 mit_packets=len(mt),mit_walk=int(same.sum()),mit_stand=int((flags==0).sum()),
                 mit_other=int((flags==-1).sum()),mit_heartbeat_anomalies=int(broken.sum()),
                 first_y_to_walk_ms=float((mt[same][0]-t[y!=0][0])/MS) if same.any() and (y!=0).any() else None,
                 **gaps)
    commands=[dict(case=name,board_ns=int(row[0]),host_mono_ns=int(row[1]),shard=int(row[2]),
               line=int(row[3]),x=float(z[0]),y=float(z[1]),yaw=float(z[2]),
               reverse=bool(sign*z[1]<0),concurrent=bool(z[1]!=0 and (z[0]!=0 or z[2]!=0)),
               mit_at_or_before=LABELS[f+2],held_during_walk=bool(o)) for row,z,f,o in zip(se2,v,sig,overlap)]
    return [[summary],commands,shifts,[dict(case=name,**r) for r in clean],anomalies]


TABLES=('横移审计.csv','仲裁逐包.csv','MIT模式切换.csv','纯横移稳定值.csv','时钟缺口.csv')


def run(check):
    src=sources()
    ref=version(src)
    if check:
        require(load(OUT/'sources.json')==ref,'source drift')
        for filename,h in load(OUT/'index.json').items():
            require(sha(OUT/filename)==h,'artifact changed')
    else:
        OUT.mkdir(exist_ok=False)
        (OUT/'sources.json').write_text(json.dumps(ref,ensure_ascii=False,indent=2)+'\n')
    all_rows=[]
    with ProcessPoolExecutor(4) as pool:
        for name in NAMES[1:]+NAMES[:1]:
            m=src[name][0]
            data=read(name,src[name],pool)
            dest=OUT/f'{name}.npz'
            if check:
                with np.load(dest,allow_pickle=False) as archive:
                    for field in data:
                        np.testing.assert_array_equal(archive[field],data[field])
            else:
                np.savez(dest,**data)
            out=metrics(name,m,data)
            print(name,out[0][0],flush=True)
            all_rows.append(out)
    for i,filename in enumerate(TABLES):
        rows=[row for report in all_rows for row in report[i]]
        file=OUT/filename
        if not check:
            with file.open('x',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        with file.open(encoding='utf-8-sig') as f:
            require(list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in r.items()}
                                              for r in rows],'CSV mismatch')
        print(filename,len(rows))
    require(ref==version(src),'inputs changed during audit')
    if not check:
        (OUT/'index.json').write_text(json.dumps({p.name:sha(p) for p in sorted(OUT.iterdir())},
                                               ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode_group=parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--run',action='store_true')
    mode_group.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
