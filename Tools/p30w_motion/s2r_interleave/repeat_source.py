"""Read only original synchronized logs. No model, controller, or remote interface."""
from pathlib import Path
from io import BytesIO
import gzip,json,sqlite3,runpy
from contextlib import closing
import numpy as np
from .repeat_sim import ROOT,LAB,SESSION,check,digest,rows,MS

B=LAB/'P30W_运动采集/步控_20261212T020144_818778464Z'
D=LAB/'P30W_运动采集'/SESSION
CODEC=Path.home()/'.cache/p30-walk-capture/x86-debebd3dafed3d10aaba2ba9/latentos/codec'
PINS={
 B/'同步影像/时间对齐/逐帧IMU.sqlite3':'6732dc1f5c4211d4ec896f969aaf22b25eab1282b0112cb3d98c3170e8d3b5a7',
 B/'同步影像/video2/0000001.mjpg':'55c0a269f2342105b9148a7b670642824437ad9e2fec1ccc615258f0f63923e5',
 B/'同步影像/video2/0000001.jsonl':'aa20692741f73e347e413519e1a3a181d2cf65eba209f00f64f38028b64cfdaa',
 B/'raw/000022.jsonl.gz':'5a49f7a630f08519f804934356b12feda17f6e3a3c1ec42db714619d39872c2f',
 B/'raw/000023.jsonl.gz':'0cade432440380dca09a89ffe2a95cc2b3a899500c1b3c44700d10df784517fc',
 ROOT/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
 ROOT/'视觉/图像交付核对01/原片.csv':'15f3fc676b4a97f0484fe24704fa9b3d99db3d6b48ed402afbad61cd40177280',
 CODEC/'JointStateData.py':'3a62cdd0604baad2c7d06e4f45bfb05f00c6e7b83f5c8ffc88bcfbd8734ff25c',
 CODEC/'Se2VelocityCommandData.py':'b8ecba425b0eaa05b9170f8d87988294ae025889958a0583c2b0c8700906a9ec'}

def data_b():
    database=B/'同步影像/时间对齐/逐帧IMU.sqlite3'
    wal=database.with_name(database.name+'-wal')
    check(not wal.exists() or wal.stat().st_size==0,'pending WAL')
    frames=[json.loads(x) for x in (B/'同步影像/video2/0000001.jsonl').read_text().splitlines()]
    check(len(frames)==864 and len(set(x['boot_id'] for x in frames))==1 and all(
        x['epoch']==1 and x['sequence']==i+1 and x['jpeg_markers'] for i,x in enumerate(frames)),'B')
    begin,stop=(x['board_unix_ns'] for x in [frames[0],frames[-1]])
    with closing(sqlite3.connect(database.as_uri()+'?immutable=1&mode=ro',uri=True)) as db:
        samples=db.execute('SELECT send_ns,host_rx_mono_ns,wx,wy,wz,frozen FROM imu WHERE send_ns BETWEEN ? AND ? ORDER BY id',
                        (begin-20*MS,stop+20*MS)).fetchall()
    ts,h,wx,wy,wz,flag=map(np.array,zip(*samples))
    check(not flag.any(),'frozen IMU')
    state=runpy.run_path(str(CODEC/'JointStateData.py'))['JointStateData']
    velocity=runpy.run_path(str(CODEC/'Se2VelocityCommandData.py'))['Se2VelocityCommandData']
    keys=['FL_foot_joint','RL_foot_joint','FR_foot_joint','RR_foot_joint']
    ct=[];cmd=[];st=[];dq=[]
    for chunk in [22,23]:
        with gzip.open(B/f'raw/{chunk:06d}.jsonl.gz','rt') as f:
            for line in f:
                _,_,topic,wire=json.loads(line)
                if topic not in ('latentos/joint_state','latentos/mc/se2_velocity_command'):continue
                src=BytesIO(bytes.fromhex(wire))
                msg=(state if topic=='latentos/joint_state' else velocity).decode(src)
                check(not src.read(1) and msg.schema_version==msg.SCHEMA_VERSION,'schema')
                if topic=='latentos/joint_state':
                    check(len(set(msg.joint_name))==16,'joint order')
                    st.append(msg.send_time_ns)
                    dq.append([msg.velocity[msg.joint_name.index(k)] for k in keys])
                else:
                    ct.append(msg.send_time_ns)
                    cmd.append([msg.x,msg.y,msg.yaw])
    table=[dict(seq=x['sequence'],segment=1,offset=x['offset_bytes'],length=x['length_bytes'],
                board_ns=x['board_unix_ns'],host_ns=x['host_rx_mono_ns'],raw_ns=x['v4l2_mono_ns'],
                dequeue_ns=x['board_dequeue_mono_ns'],sha256='') for x in frames]
    return (begin,stop),[table],[ts,h,np.array([wx,wy,wz]).T,*map(np.array,(ct,cmd,st,dq))]

def data_d(duration):
    with np.load(ROOT/'备份/全场母源.npz',allow_pickle=False) as a:
        sensor=[a['raw_imu_send_ns'],a['raw_imu_mono_ns'],a['raw_imu'][:,3:6],a['raw_cmd_send_ns'],
                   a['raw_cmd'],a['send_ns'],a['dq'][:,3::4]]
        check(list(a['joint_names'][3::4])==[s+'_foot_joint' for s in ('FL','RL','FR','RR')],'D order')
    begin=int(sensor[0][0])+60000*MS
    stop=begin+duration
    index=rows(ROOT/'视觉/图像交付核对01/原片.csv')
    groups=[]
    for cam in ('video2','video0'):
        table=[{k:int(x[k]) if k!='sha256' else x[k] for k in
             ('seq','segment','offset','length','board_ns','host_ns','raw_ns','dequeue_ns','sha256')}
             for x in index if x['camera']==cam and begin<=int(x['board_ns'])<=stop]
        groups.append(table)
    return (begin,stop),groups,sensor

def verify_window(session,interval,arrays):
    begin,stop=interval
    hold=[]
    out=dict(session=session,begin_ns=begin,end_ns=stop,duration_s=(stop-begin)*1e-9)
    for label,t,x in [('imu',arrays[0],arrays[2]),('cmd',arrays[3],arrays[4]),('state',arrays[5],arrays[6])]:
        i,j=t.searchsorted(begin,'right')-1,t.searchsorted(stop)
        check(i>=0 and j<len(t) and np.all(np.diff(t)>0) and np.isfinite(x).all(),label)
        gap=np.diff(t[i:j+1]).max()
        span=x[i:j+1]
        vmax=float(np.max(np.linalg.norm(span,axis=1))) if label=='imu' else float(np.abs(span).max())
        out[label+'_bracket_n']=len(span)
        out[label+'_gap_ms']=gap/MS
        out[label+'_peak']=vmax
        if label=='imu':
            rx=np.diff(arrays[1][i:j+1])
            out['rx_over20']=int((rx>20*MS).sum())
            out['max_rx_ms']=max(rx)/MS
            out['wz_int_deg']=float(np.degrees(np.diff(t[i:j+1])@((span[1:,2]+span[:-1,2])*5e-10)))
    return out

def streams():
    for p,pin in PINS.items():check(p.resolve()==p and digest(p)==pin,p.name)
    b=data_b()
    d=data_d(b[0][1]-b[0][0])
    for name,(interval,groups,arr) in zip(('B','D'),(b,d)):
        report=verify_window(name,interval,arr)
        yield name,report,groups

if __name__=='__main__':
    for name,r,group in streams():print(name,r,[len(g) for g in group])
