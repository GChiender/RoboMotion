"""Reproduce 3D yaw residuals and timing on frozen P30W optical increments."""
import csv, gzip, hashlib, json
from pathlib import Path
from collections import defaultdict
from math import sin,cos,radians,atan2,degrees,acos
import numpy as np
from s2r_transfer import sessions as raw
from .pair_gate import wrap
M=raw.MS
require=raw.require
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'unit_tests/task_p30w_s2r_mapshift/sync'
PIN='676222dd49ac8603303e4331b1c88903aeb20430c18bde196485493db5d0c20e'
def sample(imu,t):
    clock,host,q=imu
    j=int(clock.searchsorted(t))
    require(j<len(clock) and t>=clock[0],'outside IMU')
    if t==clock[j]:return q[j],int(host[j])
    d=int(clock[j]-clock[j-1])
    require(0<d<=10*M,'IMU gap')
    lo,hi=q[j-1],q[j]
    dot=lo@hi
    if dot<0:hi=-hi
    theta=acos(min(1.,abs(dot)))
    u=float(t-clock[j-1])/d
    if theta<1e-8:rot=(1-u)*lo+u*hi
    else:rot=(sin((1-u)*theta)*lo+sin(u*theta)*hi)/sin(theta)
    return rot/np.linalg.norm(rot),int(max(host[j-1],host[j]))

def product(a,b):
    x,y,z,w=a
    X,Y,Z,W=b
    return np.array((x*W+X*w+y*Z-z*Y,y*W+Y*w+z*X-x*Z,z*W+Z*w+x*Y-y*X,w*W-x*X-y*Y-z*Z))

def advance(q,angles):
    a=np.radians(np.asarray(angles))
    b=np.linalg.norm(a)
    if b==0:return q
    return product(q,np.r_[a*(sin(.5*b)/b),cos(.5*b)])

def yaw(q):
    x,y,z,w=q
    return degrees(atan2(2*(x*y+z*w),1-2*(y*y+z*z)))

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def locked():
    f=SOURCE/'SHA256SUMS'
    require(sha(f)==PIN,'prior version')
    local={name:checksum for checksum,name in (line.split('  ',1) for line in f.read_text().splitlines())}
    result={}
    for name in ('验证图像.csv','验证时段.csv','姿态窗.csv','验证.json'):
        path=SOURCE/'正式'/name
        require(sha(path)==local[str(path.relative_to(ROOT))],'bad data '+name)
        with path.open(encoding='utf-8-sig') as fp:
            result[name]=json.load(fp) if path.suffix=='.json' else list(csv.DictReader(fp))
    return result

def imu_data(event,meta):
    s=event[0]
    run,_,digests=raw.SOURCES[s]
    base=raw.BASE/'P30W_运动采集'/run
    require(sha(base/'session.json')==digests[0] and raw.match(s,json.loads((base/'session.json').read_text())),'device')
    samples=[]
    for name,digest in sorted(meta['inputs'].items()):
        if not name.endswith('jsonl.gz'):continue
        f=base/'raw'/name
        require(f.resolve()==f and sha(f)==digest,'source mismatch')
        with gzip.open(f,'rb') as data:
            for line in data:
                if b'"latentos/imu"' not in line:continue
                _,host,topic,payload=json.loads(line)
                require(topic=='latentos/imu','wrong topic')
                stamp,r=raw.decode('imu',bytes.fromhex(payload))
                samples.append((stamp,host,r[6:10]))
    require(len(samples)==meta['imu_records'],'packet count')
    t,host,q=map(np.asarray,zip(*samples))
    require((np.diff(t)>0).all() and (np.diff(host)>=0).all(),'order')
    n=np.linalg.norm(q,axis=1)
    require(abs(n-1).max()<.01,'quaternion')
    return t,host,q/n[:,None]

def camera(cam,camera,start,count,frames,steps,imu):
    # seq in the interval table is the sequence at the RIGHT endpoint.
    subset=[steps[cam,start+i] for i in range(count)]
    images=[frames[camera,start-1+j] for j in range(count+1)]
    stamps=[int(x['t']) for x in images]
    arrivals=[int(x['host']) for x in images]
    require(all(x<=y for x,y in zip(arrivals,arrivals[1:])),'reordered frames')
    first=stamps[0]+11*M
    last=stamps[-1]+11*M
    start_q,early=sample(imu,first)
    last_q,complete=sample(imu,last)
    old_q,prior=sample(imu,last-100*M)
    require(early<=prior<=complete,'clock')
    estimate=start_q
    for i,r in enumerate(subset):
        require(r['state']=='ok' and int(r['signed'])!=0 and
            int(r[cam+'_a'])==stamps[i] and int(r[cam+'_b'])==stamps[i+1],'chain')
        estimate=advance(estimate,[float(r[cam+'_image_'+key]) for key in 'xyz'])
    return dict(last=last,host=arrivals[-1],imu_host=complete,
        ready=max(arrivals[-1],complete),span=(last-first)/M,
        residual=wrap(yaw(last_q)-yaw(estimate)),stale=wrap(yaw(old_q)-yaw(estimate)),
        turn=wrap(yaw(last_q)-yaw(old_q)),strict=int(all(float(r['skew_ms'])<=10 and not int(r[cam+'_gap'])
              and not int(r[cam+'_camera_late']) for r in subset)))

def measure():
    source=locked()
    poses=source['姿态窗.csv']
    for event,meta in sorted(source['验证.json']['cases'].items()):
        imu=imu_data(event,meta)
        frames={(r['camera'],int(r['seq'])):r for r in source['验证图像.csv'] if r['event']==event}
        steps={(cam,int(r[cam+'_seq'])):r for r in source['验证时段.csv'] if r['event']==event and r['state']=='ok'
                 for cam in ('rear','front')}
        for row in poses:
            if row['event']!=event or row['ms']!='11' or int(row['n']) not in (5,10,30):continue
            n=int(row['n'])
            pair=[]
            for cam,name in [('rear','video0'),('front','video2')]:
                item=camera(cam,name,int(row[cam+'_seq']),n,frames,steps,imu)
                require(abs(item['residual']-float(row[cam+'_flow_yaw']))<1e-7 and
                    abs(item['span']-float(row[cam+'_ms']))<1e-5,'SO3 check')
                pair.append(item)
            a,b=pair
            require(int(row['strict'])==min(a['strict'],b['strict']),'quality')
            require(abs(a['last']-b['last'])<=12*M,'skew')
            avg=.5*(a['residual']+b['residual'])
            stale=.5*(a['stale']+b['stale'])
            diff=abs(a['residual']-b['residual'])
            last=max(a['host'],b['host'])
            ready=max(a['ready'],b['ready'])
            yield dict(event=event,n=n,sign=int(row['sign']),pad=row['pad_agree'],strict=int(row['strict']),
                separate=int(row['separate']),rear_seq=int(row['rear_seq']),front_seq=int(row['front_seq']),
                rear_end=a['last'],front_end=b['last'],rear_span=a['span'],front_span=b['span'],
                rear_host=a['host'],front_host=b['host'],rear_imu=a['imu_host'],front_imu=b['imu_host'],
                ready_host=ready,wait_ms=(ready-last)/M,pair_ms=abs(a['host']-b['host'])/M,
                rear=a['residual'],front=b['residual'],mean=avg,old_mean=stale,
                rear_turn=a['turn'],front_turn=b['turn'],gap=diff,agree=int(diff<=.6),
                same_sign=int(a['residual']*b['residual']>0),
                alarm=int(abs(avg)>1.5),early_alarm=int(abs(stale)>1.5))

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        for flag,ok in [('all',True),('strict',r['strict']),('positive',r['sign']>0),('negative',r['sign']<0),
                       ('manual',r['pad']=='1'),(r['event'],True)]:
            if not ok:continue
            for independent in range(1+r['separate']):
                groups[r['event'][0],flag,r['n'],independent].append(r)
    for (session,part,n,separate),group in sorted(groups.items()):
        q=lambda k,p:float(np.percentile([abs(x[k]) for x in group],p))
        eq=[x for x in group if x['agree']]
        yield dict(session=session,part=part,n=n,separate=separate,windows=len(group),
            mu_p50=q('mean',50),mu_p95=q('mean',95),mu_max=q('mean',100),old_p50=q('old_mean',50),
            over=sum(x['alarm'] for x in group),old_over=sum(x['early_alarm'] for x in group),
            matched_only=sum(x['alarm'] and not x['early_alarm'] for x in group),
            old_only=sum(x['early_alarm'] and not x['alarm'] for x in group),
            agree=len(eq),same=sum(x['same_sign'] for x in eq),
            equal_over06=sum(abs(x['mean'])>.6 for x in eq),
            equal_over15=sum(x['alarm'] for x in eq),equal_old_only=sum(x['early_alarm'] and not x['alarm'] for x in eq),
            equal_max=max((abs(x['mean']) for x in eq),default=None),
            extra_wait=sum(x['wait_ms']>0 for x in group),wait_p95=q('wait_ms',95),wait_max=q('wait_ms',100),
            pair_p95=q('pair_ms',95),pair_max=q('pair_ms',100),span_min=min(min(x['front_span'],x['rear_span']) for x in group),
            span_max=max(max(x['front_span'],x['rear_span']) for x in group))
