"""Read and validate the immutable optical estimates and original host timeline."""
from dataclasses import dataclass,replace
from pathlib import Path
import json,hashlib,sys
import numpy as np
from s2r_horizon.optic_extract import VIS,f,dump,read,table,require,offline
from .timing import Pair,M

INPUT=VIS/'在线余转01'
INPUT_SHA='fb9cbd0ac178176978ea0ee53bfc6b7a462c68e352738af7770adbd3a4bcfbf4'
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_margin/timing/plan.md'


@dataclass(frozen=True,slots=True)
class Image:
    p:Pair
    work:int
    low:bool
    held:bool
    def rx(self):return max(self.p.arrived)


def files():
    here=Path(__file__).parent
    return {p.name:f.digest(p) for p in [here/'timing.py',here/'timing_source.py',here/'timing_run.py',PLAN]}


def read_verified(batch):
    require(batch in ('D1','D2'),'split')
    require(f.digest(INPUT/'SHA256SUMS')==INPUT_SHA,'frozen optical estimates')
    for line in (INPUT/'SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        require(f.digest(INPUT/p)==h,'input changed')
    raw=f.RAW/'主操作段_原频率.npz'
    require(f.digest(raw)==f.NPZ,'telemetry changed')
    with np.load(raw) as z:
        require(z['imu_fields'][5]=='wz' and z['cmd_fields'][2]=='yaw','channels')
        imu=[(int(h),int(t),float(rate)) for h,t,rate in zip(z['imu_host_mono_ns'],z['imu_board_ns'],z['imu'][:,5],strict=True)]
        cmd=[(int(h),float(rate)) for h,rate in zip(z['cmd_host_mono_ns'],z['cmd'][:,2],strict=True)]
    require(all(b[0]>a[0] and b[1]>a[1] for a,b in zip(imu,imu[1:])),'clock')
    folder=INPUT/batch/'轻量'
    frames=read(folder.parent/'来源.csv')
    image=[]
    for r,c,left,right in zip(read(folder/'轨迹.csv'),read(folder/'时间.csv'),frames[::2],frames[1::2],strict=True):
        def pair(k,cast=int):return tuple(cast(q[k]) for q in (left,right))
        idx=pair('seq')
        require(pair('camera',str)==('video0','video2') and idx==(int(r['seq']),)*2 and
          pair('host')==(int(r['rx0']),int(r['rx2'])) and pair('board')==(int(r['t0']),int(r['t2'])) and
          int(c['seq'])==idx[0] and int(c['rx'])==max(pair('host')),'records')
        p=Pair(idx,pair('board'),pair('uncertainty'),pair('host'),pair('sha256',str),
               (float(r['rate0'] or 0),float(r['rate2'] or 0)),r['state'] in ('first','observed'))
        image.append(Image(p,round(float(c['work_ms'])*M),
                          bool(int(r['low'])),bool(int(r['held']))))
        require(image[-1].work==int(c['ready'])-int(c['rx']),'sampled work duration')
    t0=image[0].rx();t1=image[-1].rx()+40*M
    # Include a short prefix to initialize the IMU clock and no samples from the prior split.
    begin=image[0].p.stamp[1]
    imu=[q for q in imu if q[1]>=begin and q[0]<=t1]
    cmd=[q for q in cmd if t0-80*M<=q[0]<=t1]
    require(min(q[0] for q in imu)<t0 and cmd[0][0]<=t0,'initial samples')
    return imu,cmd,image,t0,t1


def truth(data):
    imu,cmd,image,t0,t1=data
    now=np.arange(t0,t1,M,dtype=np.int64)
    host=np.array([x[0] for x in imu],np.int64)
    board=np.array([x[1] for x in imu],np.int64)
    gyro=np.array([x[2] for x in imu])
    ix=host.searchsorted(now,side='right')-1
    ok=now-host[ix]<=20*M
    flags=(abs(gyro)>.05)
    j=board.searchsorted(board-500*M,side='right')-1
    counts=np.r_[0,np.cumsum(flags)]
    quiet=(j>=0)&(counts[1:]==counts[np.maximum(j,0)])
    gaps=(np.diff(board)>10*M)|(np.diff(host)>20*M)
    cg=np.r_[0,np.cumsum(gaps)]
    healthy=(cg==cg[np.maximum(j,0)])
    valid=ok&healthy[ix]&(j[ix]>=0)
    live=np.where(valid,quiet[ix].astype(int),-1)
    posed=np.array([abs(y)>.01 for x,y in cmd])
    cx=np.array([x for x,y in cmd],np.int64)
    ci=cx.searchsorted(now,'right')-1
    intentions=np.where(now-cx[ci]<=80*M,posed[ci].astype(int),-1)
    armed=False;events=[]
    for k,x in enumerate(host):
        if abs(gyro[k])>.14 and not armed:
            armed=True
        if armed and quiet[k] and healthy[k]:
            nxt=np.flatnonzero(~quiet[k:])
            end=t1 if not len(nxt) else host[k+int(nxt[0])]
            events.append((int(x),int(end)))
            armed=False
    return now,live,intentions,events


def designs(data):
    imu,cmd,image,t0,t1=data
    obs=[x for x in image if x.held]
    now,live,intentions,events=truth(data)
    require(len(events)==len(obs),'original motion anchors')
    jobs=[('clean',0,0,0)]
    for k,x in enumerate(obs,1):
        for key in ('work60','work300','right_late','skew','wrong_id','repeat','lost','gap12','gap55','gap300','both300','queue80'):
            jobs.append((key,k,x.p.seq[0],x.rx()))
    for j,(a,b) in enumerate(events,1):
        if b==t1:continue
        # The first rising sample after an accepted low-rate interval, independent of our gate.
        for key in ('restart12','restart55','replay_imu','common','common_fresh'):
            jobs.append((key,j,0,b))
    return jobs


def inject(data,spec):
    kind,k,seq,base=spec
    imu,cmd,image,t0,t1=data
    packets=[]
    for h,stamp,value in imu:
        if kind.startswith('gap') and base-2*M<=h<base+(int(kind[3:])-2)*M:continue
        if kind.startswith('restart') and base<=h<base+int(kind[7:])*M:continue
        if kind=='both300' and base-2*M<=h<base+298*M:continue
        if kind=='queue80' and base-5*M<=h<base+75*M:
            h=base+75*M
        if kind in ('common','common_fresh','replay_imu') and base<=h<base+700*M:value=0.
        packets.append((h,stamp,value))
    delivered=[];ready=0
    for i,x in enumerate(image):
        p=x.p
        if p.seq[0]==seq:
            if kind in ('work60','work300'):x=replace(x,work=x.work+int(kind[4:])*M)
            if kind=='right_late':p=replace(p,arrived=(p.arrived[0],p.arrived[1]+300*M))
            if kind=='skew':p=replace(p,stamp=(p.stamp[0],p.stamp[1]-12*M))
            if kind=='wrong_id':p=replace(p,seq=(seq,seq-1))
            if kind=='repeat':p=replace(p,digest=(p.digest[0],image[i-1].p.digest[1]))
            if kind=='lost':continue
        if kind=='both300' and base<=x.rx()<base+300*M:continue
        if kind in ('common','common_fresh') and base<=x.rx()<base+700*M:
            p=replace(p,rates=(0.,0.),digest=delivered[-1][1].p.digest if kind=='common' else p.digest)
            x=replace(x,low=True)
        x=replace(x,p=p)
        ready=max(ready,x.rx())+x.work
        if ready<=t1:delivered.append((ready,x))
    return packets,delivered
