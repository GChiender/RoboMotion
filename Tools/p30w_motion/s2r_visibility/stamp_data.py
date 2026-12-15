"""Use immutable local archives. Only numeric comparisons and local digests are emitted."""
import csv, gzip, hashlib, json, sqlite3, sys
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from s2r_transfer import sessions
from s2r_rgb.inputs import OLD, LIVE_RECORD, BASE, CAM, jsonl, sha, require, write
from s2r_initial.optic import shift,table
from .stamp import windows, MS, transfer
cv2.setNumThreads(1)
V=BASE/'P30W_仿真训练'/LIVE_RECORD.name/'视觉'
SESSIONS={'C':OLD,'D':LIVE_RECORD}
CLOCKS={'C':(V/'停车航向01/long/clock/frames.jsonl','591b1433a8777aa35f390d426023607637fc6424ce29d0624adb7ccfec70e5cf'),
        'D':(V/'本台图像时序01/frames.jsonl','78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6')}
FROZEN={V/'图像时移01/D1冻结.json':'0284df7c8430fe91c0c6d86ea5d15bc734ed49b3a14c42e4e2c3cc09c220972e',
        V/'转向回环01/纯视觉长转.csv':'f3d162e3ab80273f5acd8cbc67c871c9f5ddbe12ca7336730a3039bc70c08441',
        V.parent/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3'}
@lru_cache(maxsize=6)
def segment(name,cam,i):
    raw=SESSIONS[name]/'同步影像'/cam/f'{i:07d}.jsonl'
    rows=jsonl(raw)
    for idx,r in enumerate(rows):
        r.update(idx=idx,segment=i)
    return rows

def source_clocks(name):
    p,digest=CLOCKS[name]
    require(sha(p)==digest,'clock changed')
    rows=jsonl(p)
    require(len(rows)==(12800 if name=='C' else 10602),'clock length')
    pair_table=[]; side_table=[]
    stamps={}; ages={}
    for k,cam in enumerate(CAM):
        side=rows[k::2]
        for r in side:
            f=segment(name,cam,r['segment'])[r['idx']]
            require(f['v4l2_mono_ns']==r['v4l2_ns'] and f['board_unix_ns']==r['board_ns']
                  and f['board_dequeue_mono_ns']-f['v4l2_mono_ns']==r['dequeue_ns']
                  and f['sequence']==r.get('source_seq',r['seq']) and f['epoch']==1
                  and r['camera']==cam and f['host_rx_mono_ns']==r['host_ns'],'raw clock')
        seq=np.array([r.get('source_seq',r['seq']) for r in side])
        b=stamps[cam]=np.array([r['v4l2_ns'] for r in side])
        q=ages[cam]=np.array([r['dequeue_ns'] for r in side])
        residual=transfer(seq,b,q)
        for label,arr in [('age',q),('next_gap',np.diff(b)),('dequeue_minus_next',residual)]:
            side_table.append(stats(name,cam,label,arr))
    skew=stamps['video0']-stamps['video2']
    slow=np.maximum(ages['video0'],ages['video2'])
    side_table.extend([stats(name,'pair','rear_minus_front',skew),stats(name,'pair','slower_age',slow)])
    for i in range(len(seq)):
        a,b=rows[2*i:2*i+2]
        require(a['seq']==b['seq']==i,'pair')
        row=dict(session=name,seq=seq[i],rear_minus_front_ns=skew[i],slower_dequeue_ns=slow[i])
        for tag,r in [('rear',a),('front',b)]:
            row[tag+'_stamp_ns']=r['v4l2_ns']
            row[tag+'_age_ns']=r['dequeue_ns']
            row[tag+'_minus_next_ns']=r['v4l2_ns']+r['dequeue_ns']-stamps[r['camera']][i+1] if i+1<len(seq) else None
        pair_table.append(row)
    return side_table,pair_table

def stats(name,cam,label,arr):
    qs=np.percentile(arr,[0,5,50,95,100])/MS
    return dict(session=name,camera=cam,measure=label,n=len(arr),minimum_ms=qs[0],p05_ms=qs[1],
                median_ms=qs[2],p95_ms=qs[3],maximum_ms=qs[4],negative=int(sum(arr<0)),within1=int(sum(abs(arr)<=MS)))

def imu(c):
    p=OLD/'同步影像/时间对齐/逐帧IMU.sqlite3'
    raw={}
    with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as cx:
        data=cx.execute('SELECT send_ns,wz FROM imu WHERE abs(wz)>.5 ORDER BY send_ns').fetchall()
        idx=windows(np.array([a for a,b in data]),np.array([b for a,b in data]))
        bounds=[(a-1000*MS,b+1000*MS) for a,b in idx]
        query='SELECT send_ns,wz,shard,line FROM imu WHERE '+' OR '.join(['send_ns between ? and ?']*len(bounds))+' ORDER BY send_ns'
        selected=cx.execute(query,[v for pair in bounds for v in pair]).fetchall()
        lo,hi=c[0]['board_ns'],c[-1]['board_ns']
        peak=cx.execute('select max(abs(wz)) from imu where send_ns between ? and ?',(lo,hi)).fetchone()[0]
    for shard in sorted({r[2] for r in selected}):
        f=OLD/'raw'/shard
        raw[shard]=dict(sha256=sha(f),samples=0)
        lookup={r[3]:r[:2] for r in selected if r[2]==shard}
        with gzip.open(f,'rb') as fp:
            for line,row in enumerate(fp,1):
                if b'"latentos/imu"' not in row:continue
                _,_,kind,wire=json.loads(row)
                if kind!='latentos/imu':continue
                t,v=sessions.decode('imu',bytes.fromhex(wire))
                if any(a<=t<=b for a,b in bounds):
                    require((t,v[5])==lookup.pop(line), 'raw mismatch')
                    raw[shard]['samples']+=1
        require(not lookup,'missing samples')
    t=np.array([r[0] for r in selected])
    w=np.array([r[1] for r in selected])
    require(windows(t,w)==idx,'selection changed')
    with np.load(V.parent/'备份/全场母源.npz') as inp:
        td=inp['raw_imu_send_ns'];wd=inp['raw_imu'][:,5]
    return dict(C=(t,w),D=(td,wd)),raw,peak

def frames(name,cam):
    root=SESSIONS[name]/'同步影像'/cam
    paths=sorted(root.glob('[0-9]*.jsonl'))
    for p in paths:
        require(not p.is_symlink(),'link')
        for row in segment(name,cam,int(p.stem)):
            if row['epoch']==1:yield row

def selected_frames(name,cam,ix):
    out=[[] for _ in ix]
    for r in frames(name,cam):
        t=r['board_unix_ns']
        if t is None:continue
        for j,(a,b) in enumerate(ix):
            if a-750*MS<=t<=b+750*MS:out[j].append(r)
    return out

def decode(name,cam,r):
    p=SESSIONS[name]/'同步影像'/cam/('%07d.mjpg'%r['segment'])
    require(not p.is_symlink() and p.resolve()==p,'link')
    with p.open('rb') as fp:
        fp.seek(r['offset_bytes'])
        b=fp.read(r['length_bytes'])
    require(len(b)==r['length_bytes'] and b[:2]==b'\xff\xd8' and b[-2:]==b'\xff\xd9','JPEG')
    pic=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_4)
    require(pic.shape==(180,320),'shape')
    return pic,hashlib.sha256(b).hexdigest()

def run(dest):
    dest.mkdir()
    for file,h in FROZEN.items():require(sha(file)==h,'frozen input')
    for name,base in SESSIONS.items():
        f=base/'session.json'
        require(sha(f)==sessions.SOURCES[name][2][0] and sessions.match(name,json.loads(f.read_text())),'device')
    sensors,raw,peak=imu(jsonl(CLOCKS['C'][0]))
    scales={}
    with (V/'转向回环01/纯视觉长转.csv').open() as fp:
        for r in csv.DictReader(fp):
            if int(r['event'])==1:scales[r['camera']]=float(r['px_per_turn'])
    require(json.loads((V/'图像时移01/D1冻结.json').read_text())['data']['fixed']['common']==11,'fit')
    timing=[];pairs=[];images=[];gyro=[];events=[];seen=set()
    for name,(t,w) in sensors.items():
        stats_now,p=source_clocks(name)
        timing.extend(stats_now);pairs.extend(p)
        ix=windows(t,w)
        print(name,len(ix))
        for i,(a,b) in enumerate(ix):
            k=name+str(i+1 if name=='C' else i)
            idx=(t>=a-1000*MS)&(t<=b+1000*MS)
            for ts,wz in zip(t[idx],w[idx]):
                gyro.append(dict(event=k,board_ns=ts,wz=wz))
            events.append(dict(event=k,first_ns=a,last_ns=b,imu=int(idx.sum()),max_gap_ns=int(np.diff(t[idx]).max())))
        for cam in CAM:
            for i,pack in enumerate(selected_frames(name,cam,ix)):
                k=name+str(i+1 if name=='C' else i)
                print(k,cam,len(pack),flush=True)
                last=None
                for r in pack:
                    require(r['v4l2_flags']==73729 and r['board_unix_ns']==r['v4l2_mono_ns']+r['clock_offset_ns'],'stamp')
                    image,digest=decode(name,cam,r)
                    require(digest not in seen,'duplicate image')
                    seen.add(digest)
                    dx,n=shift(last,image) if last is not None else (0.,0)
                    images.append(dict(event=k,camera=cam,seq=r['sequence'],segment=r['segment'],idx=r['idx'],
                        board_ns=r['board_unix_ns'],dequeue_ns=r['board_dequeue_mono_ns']-r['v4l2_mono_ns'],
                        uncertainty_ns=r['clock_uncertainty_ns'],blocks=n,dx=dx,visual_deg=dx*360/scales[cam],sha256=digest))
                    last=image
    for n,rs in [('整段',timing),('成对',pairs),('原帧',images),('惯导',gyro),('片段',events)]:
        table(dest/(n+'.csv'),rs)
    write(dest/'依据.json',dict(raw_C=raw,clock_C_peak_wz=peak,scales=scales,cv=cv2.__version__,numpy=np.__version__,
        sources={str(k.relative_to(V.parent)):h for k,h in list(FROZEN.items())+list(CLOCKS.values())}))
if __name__=='__main__':run(Path(sys.argv[1]))
