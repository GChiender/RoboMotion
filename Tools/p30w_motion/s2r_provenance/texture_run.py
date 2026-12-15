"""Local D-camera diagnostic. Uses no future image, gyro or action for the signal."""
from pathlib import Path
import csv,sys,hashlib,json,math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from . import texture as core

ID='手动双向三圈_20261212T100859Z'
ROOT=Path.home()/'Workspace/RoboDog/实验'
DATA=ROOT/'P30W_仿真训练'/ID
RAW=ROOT/'P30W_运动采集'/ID
FRAMES=RAW/'同步影像'
TEST=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_provenance/texture'
SOURCE={DATA/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
        DATA/'备份/双路逐帧IMU索引.csv':'9e4ad92d60a684aa18402fb9fbb93d451a5d9f7bde9b9d694bde1210df41a2cf',
        DATA/'视觉/双路时效复验01/逐侧.csv':'b730cbb054c6526632da037d91e5fd09481facf52fef3243b93d626c801fae7c'}
BATCH={'D1':(0,4796),'D2':(4803,5300)}
CAMS=['video0','video2']
METHODS=('identical','transcode','partial')
QUAL=[71,81,91,76,86]
MS=core.MS
def need(cond,key):
    if not cond:raise ValueError(key)
def sha(x):
    return hashlib.sha256(x).hexdigest()
def digest(p):return sha(p.read_bytes())
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def dump(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)

def configuration():
    files=[Path(core.__file__),Path(__file__),TEST/'plan.md']
    return dict(identifier=ID,model='P30W-C0-HW0D3',input={str(p.relative_to(ROOT)):v for p,v in SOURCE.items()},
        code={f.name:digest(f) for f in files},batches={k:list(v) for k,v in BATCH.items()},methods=list(METHODS),
        qualities=QUAL,gyro=True,opencv=cv2.__version__,numpy=np.__version__,ttl=core.AGE,pairs_in_window=5,
        min_rich=core.MIN_RICH,min_std=core.MIN_STD,min_ncc=core.MIN_NCC,min_deg=core.LIMIT,intervals=core.N)
def source_inputs():
    for f,h in SOURCE.items():need(digest(f)==h,'source checksum')
    need(json.loads((RAW/'session.json').read_text())['device']=='P30W-C0-HW0D3','device')
    imu,idx,table=SOURCE
    with np.load(imu) as z:
        t,h,g=z['raw_imu_send_ns'],z['raw_imu_mono_ns'],z['raw_imu'][:,5]
        need(z['imu_fields'][5]=='wz' and len(t)==len(h)==len(g)==107231 and
             (np.diff(t)>0).all() and (np.diff(h)>0).all(),'gyro')
    offsets={(r['camera'],int(r['sequence'])):r for r in read(idx)}
    inputs=[r for r in read(table) if r['method']=='parent']
    need(len(inputs)==len(offsets)==10602,'coverage')
    return t,h,g,offsets,inputs

def base_info(batch):
    t,h,g,offsets,inputs=source_inputs()
    a,b=BATCH[batch]
    results=[]
    for ch in CAMS:
        before=None;segment=0
        views=[r for r in inputs if r['camera']==ch]
        for i in range(a,b+1):
            r=views[i];s=offsets[ch,i]
            if segment!=int(r['segment']):
                segment=int(r['segment'])
                metadata=[json.loads(line) for line in (FRAMES/ch/f'{segment:07d}.jsonl').read_text().splitlines()]
            idx=int(r['idx'])
            m=metadata[idx]
            now=int(r['host']);at=int(r['board']);stamp=int(r['stamp'])
            p=s['mjpg_file']
            need(p==f'{ch}/{segment:07d}.mjpg' and int(s['epoch'])==1 and
                 (i,at,int(r['pts_ns']),now,int(s['offset_bytes']),int(s['length_bytes']))==
                 (m['sequence'],m['board_unix_ns'],m['v4l2_mono_ns'],m['host_rx_mono_ns'],m['offset_bytes'],m['length_bytes'])
                 and int(s['board_unix_ns'])==at and int(r['seq'])==i,'wire')
            j=min(int(t.searchsorted(at,side='right')),int(h.searchsorted(now,side='right')))-1
            need(j>=0 and h[j]==int(r['imu_recv']) and at-t[j]==int(r['imu_age']),'causal anchor')
            delta=None
            if before is not None:
                need(before['pts']<int(r['pts_ns']) and before['host']<now,'order')
                delta=core.rate(t,g,h,before['board'],at,now)
            speed=math.radians(delta)*1.e9/(at-before['board']) if delta is not None else None
            v=dict(batch=batch,camera=ch,seq=i,pts=int(r['pts_ns']),board=at,host=now,stamp=stamp,age_ms=(now-stamp)/MS,
                imu_idx=j,imu_send=t[j],imu_rx=h[j],file=p,offset=m['offset_bytes'],length=m['length_bytes'],
                raw=r['sha256'],degrees=delta,speed=speed,band=core.classify(speed))
            results.append(v);before=v
    return results

def packet(r):
    with (FRAMES/r['file']).open('rb') as f:
        f.seek(r['offset'])
        z=f.read(r['length'])
    need(len(z)==r['length'] and sha(z)==r['raw'] and z[:2]==b'\xff\xd8' and z[-2:]==b'\xff\xd9','source JPEG')
    return z
def decode(z,small=True):
    flag=cv2.IMREAD_REDUCED_GRAYSCALE_4 if small else cv2.IMREAD_GRAYSCALE
    x=cv2.imdecode(np.frombuffer(z,dtype=np.uint8),flag)
    need(x is not None and x.shape==((180,320) if small else (720,1280)),'resolution')
    return x
def update(det,r,im,fingerprint):
    return det.step(r['board'],r['host'],im,fingerprint,r['degrees'],r['host']-r['stamp'])

def stream(block):
    detector=core.Check()
    out=[]
    for r in block:
        z=packet(r)
        ans=update(detector,r,decode(z),r['raw'])
        out.append(dict(**r,**ans))
    return out

def synthetic(x,i):
    shifted=cv2.convertScaleAbs(x,alpha=1.,beta=(-2,1,-1,2,0)[i])
    ok,jpeg=cv2.imencode('.jpg',shifted,[cv2.IMWRITE_JPEG_QUALITY,QUAL[i]])
    need(ok,'transcode')
    return decode(jpeg),sha(jpeg)

def inject(job):
    test,block=job
    anchor=block[0]
    z=packet(anchor)
    origin=decode(z,False)
    start,stop=block[1],block[-1]
    steps=[];events=[]
    mixed={r['band'] for r in block[1:]}
    group=next(iter(mixed)) if len(mixed)==1 else 'mixed'
    common=dict(batch=anchor['batch'],camera=anchor['camera'],panel=test,first=start['seq'],last=stop['seq'],
                 initial=start['band'],group=group,anchor=anchor['seq'])
    full=[decode(packet(r),False) for r in block[1:]]
    for mode in METHODS:
        detector=core.Check()
        update(detector,anchor,decode(z),anchor['raw'])
        first=None;hash_alarm=None
        prev=anchor['raw']
        for i,r in enumerate(block[1:]):
            if mode=='identical':im,digest=decode(z),anchor['raw']
            else:
                v=origin.copy()
                if mode=='partial':v[540:]=full[i][540:]
                im,digest=synthetic(v,i)
            q=update(detector,r,im,digest)
            if q['cause']!='none' and first is None:first=(r,q['cause'])
            if digest==prev and hash_alarm is None:hash_alarm=i
            prev=digest
            steps.append(dict(**common,mode=mode,seq=r['seq'],injected=digest,**q))
        events.append(dict(**common,mode=mode,hash_tick=hash_alarm,
            alarm=first[0]['seq'] if first else None,reason=first[1] if first else 'miss',
            lag_ms=(first[0]['host']-start['host'])/MS if first else None,
            board_lag_ms=(first[0]['board']-start['board'])/MS if first else None,
            last_valid_age_ms=(first[0]['host']-anchor['stamp'])/MS if first else None,
            hit=int(first is not None),covered=int(all(r['degrees'] is not None and r['age_ms']<=250 for r in block[1:]))))
    return events,steps

def cases(block):
    jobs=[]
    for j in range(0,len(block)-5,5):jobs.append(('fixed',block[j:j+6]))
    for j in range(1,len(block)-4):
        if block[j]['band']=='slow':jobs.append(('slow_edge',block[j-1:j+5]))
    return jobs

def run(out,batch):
    cv2.setNumThreads(1)
    cfg=configuration()
    if batch=='D1':
        out.mkdir()
        dump(out/'冻结.json',cfg)
    else:need(json.loads((out/'冻结.json').read_text())==cfg,'frozen design changed')
    rows=base_info(batch)
    folder=out/batch
    folder.mkdir()
    blocks=[[r for r in rows if r['camera']==s] for s in CAMS]
    extra=[]
    with ProcessPoolExecutor(6) as pool:
        original=[v for group in pool.map(stream,blocks) for v in group]
        write(folder/'原片基线.csv',original)
        print('normal',batch,len(original),Counter(r['cause'] for r in original),Counter(r['status'] for r in original),flush=True)
        for block in blocks:extra.extend(cases(block))
        tests=list(pool.map(inject,extra,chunksize=6))
    events=[v for e,_ in tests for v in e]
    details=[v for _,d in tests for v in d]
    write(folder/'事件.csv',events)
    write(folder/'注入过程.csv',details)
    for panel in ('fixed','slow_edge'):
        for mode in METHODS:
            sub=[e for e in events if e['panel']==panel and e['mode']==mode]
            print(panel,mode,Counter((e['group'],e['reason']) for e in sub),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
