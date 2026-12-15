"""Causal frame alignment index for the archived D session. Contains no media or raw sensor payloads."""
import csv,json,sys,gzip,io
from pathlib import Path
import numpy as np
if __package__:
    from .vault_time import Inputs,causal,stat,need
    from .vault_packets import codec,fields
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from vault_time import Inputs,causal,stat,need
    from vault_packets import codec,fields


def build(backup,raw,dest):
    src=Inputs(backup,raw)
    with np.load(src.at('索引/全场母源.npz')) as a:
        t=a['raw_imu_send_ns'];m=a['raw_imu_mono_ns']
    bycam={}
    for rows in src.batches('events'):
        for _,camera,_,_,msg in rows:
            v=json.loads(msg)
            bycam.setdefault(camera,[]).append((v['frame'],int(v['board_ns']),v['mono_ns'],v['imu_minus_frame_ns']))
    cls=codec()['latentos/imu'][1]
    direct=[]
    rawpath='定向遥测实录/raw/000077.jsonl.gz'
    with gzip.open(src.at('原始/'+rawpath),'rt') as fh:
        for line,row in enumerate(fh,1):
            _,rx,k,v=json.loads(row)
            if k!='latentos/imu':continue
            data=io.BytesIO(bytes.fromhex(v))
            obj=cls.decode(data)
            need(not data.read(1) and np.isfinite(fields(obj,'imu',[])).all(),'imu')
            direct.append((obj.send_time_ns,rx,line))
    bt,hm,nums=np.array(direct,dtype=np.int64).T
    joined=[]
    for camera,arr in sorted(bycam.items()):
        frames,board,host,delta=np.array(arr,dtype=np.int64).T
        primary=causal(board,host,t,m,10_000_000)
        alt=causal(board,host,bt,hm,10_000_000)
        age=[]
        for n,i in enumerate(primary):
            j=alt[n]
            if i>=0:key,ix,r,mon='raw_imu',int(i),int(t[i]),int(m[i])
            elif j>=0:key,ix,r,mon=rawpath,int(nums[j]),int(bt[j]),int(hm[j])
            else:raise ValueError('missing IMU')
            dt=int(board[n])-r
            need(0<=dt<=10_000_000 and mon<=host[n],'unavailable')
            joined.append((camera,frames[n],board[n],delta[n],key,ix,r,dt,int(host[n])-mon))
            age.append(dt/1e6)
        print(camera,stat(age),'fallback',int((primary<0).sum()),joined[-1][4:8])
    need(len(joined)==len(set(r[:2] for r in joined))==10602,'coverage')
    with dest.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(('camera','frame','board_ns','old_imu_minus_frame_ns','source','array_index0_or_line1','imu_board_ns','age_ns','host_lead_ns'))
        w.writerows(joined)


if __name__=='__main__':build(*(Path(a).absolute() for a in sys.argv[1:]))
