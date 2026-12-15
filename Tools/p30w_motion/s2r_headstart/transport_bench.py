"""CPU-only, two-worker replay of front/rear JPEG inputs with a monotonic release queue."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from .transport import decode,resize,flip,order,require

ROOT=Path(__file__).resolve().parents[3]
TEST=ROOT/'unit_tests/task_p30w_s2r_headstart/transport'
PREV=ROOT/'unit_tests/task_p30w_s2r_split/link'
LAB=(Path.home() / 'Workspace/RoboDog/实验')
SERIES='手动双向三圈_20261212T100859Z'
CAM=LAB/'P30W_运动采集'/SERIES/'同步影像'
OLD=LAB/'P30W_仿真训练'/SERIES/'视觉/本台图像时序01'
LOCK='c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6'
PREVLOCK='dc8fd76ddd03e80f7832bacfe5b94e19301d83d70a2524901a693e4539d9eb94'
RANGES={'D2775':(2750,2830),'D运动':(4473,5049),'H2775':(2712,2792),'H6935':(6879,6959),'H8069':(7992,8072)}
ARMS='ABCCBA'
clock=time.monotonic_ns

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def read(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))

def save(f,rows):
    with f.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def checked(folder,base,pin):
    manifest=folder/'SHA256SUMS'
    require(sha(manifest)==pin,'version')
    entries={base/name:code for code,name in (line.split('  ',1) for line in manifest.read_text().splitlines())}
    def fetch(name):
        f=folder/name
        require(f.resolve()==f and sha(f)==entries[f],str(f))
        return f
    return fetch

def inputs():
    before=checked(PREV,ROOT,PREVLOCK)
    old=checked(OLD,OLD,LOCK)
    d=read(before('正式/D双摄.csv'))
    h=read(before('正式/拆分15Hz.csv'))
    info=list(map(json.loads,old('frames.jsonl').read_text().splitlines()))
    require(len(d)==5301 and len(h)==8074 and len(info)==10602,'inputs')
    cases={}
    for name,(lo,hi) in RANGES.items():
        group=[]
        for k in range(lo,hi):
            if name.startswith('D'):
                a=d[k]
                raw=k
                due=int(a['rear_rx']),int(a['front_rx'])
            else:
                a=h[k]
                raw=int(a['image_seq'])
                due=int(a['rr']),int(a['rf'])
            if not group:origin=min(due)
            group.append((k,raw,tuple(n-origin for n in due)))
        cases[name]=group
    return cases,d,h,info,old

def load(cases,info):
    cache={}
    blobs={}
    for name,group in cases.items():
        for _,n,_ in group:
            for k,camera in enumerate(('video0','video2')):
                z=info[n*2+k]
                require(z['camera']==camera and z['seq']==n,'image')
                f=CAM/camera/('%07d.jsonl'%z['segment'])
                if f not in cache:cache[f]=list(map(json.loads,f.read_text().splitlines()))
                entry=cache[f][z['idx']]
                require(entry['sequence']==n and entry['host_rx_mono_ns']==z['host_ns'],'frame metadata')
                with f.with_suffix('.mjpg').open('rb') as stream:
                    stream.seek(entry['offset_bytes'])
                    buf=stream.read(entry['length_bytes'])
                require(len(buf)==entry['length_bytes'],'truncated')
                blobs[n,k]=(buf,z['sha256'])
    return blobs

def replay(workers,coordinator,group,blobs,arm,run,name):
    timing=[t for _,_,t in group]
    origin=clock()+20_000_000
    sides=[[None,None] for _ in group]
    output=[]
    def work(i,k,due,submitted):
        begin=clock()-origin
        j,n,tm=group[i]
        image=decode(*blobs[n,k])
        decoded=clock()-origin
        if arm!='A':
            small=resize(image)
            reflected=flip(small)
        else:
            small=reflected=None
        done=clock()-origin
        return (image,small,reflected),dict(run=run,arm=arm,clip=name,index=i,source=j,image=n,side=k,
                 rx=tm[k],due=due,submit=submitted,begin=begin,decoded=decoded,prepared=done)
    def collect(i):
        a,b=(f.result() for f in sides[i])
        joined=clock()-origin
        arrays=[a[0],b[0]]
        if arm=='A':
            smalls=[resize(z[0]) for z in arrays]
            arrays=[(z[0],s,flip(s)) for z,s in zip(arrays,smalls)]
        ready=clock()-origin
        result=[]
        for x,(_,z) in zip(arrays,(a,b)):
            code=hashlib.sha256()
            for arr in x:code.update(memoryview(arr))
            result.append(dict(**z,joined=joined,ready=ready,pixels=code.hexdigest()))
        sides[i]=None
        return result
    for due,i,k in order(arm,timing):
        while (left:=origin+due-clock())>0:time.sleep(left/1e9)
        sides[i][k]=workers.submit(work,i,k,due,clock()-origin)
        if all(sides[i]):output.append(coordinator.submit(collect,i))
    return [z for f in output for z in f.result()]

def run(out):
    import cv2,numpy as np
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require(not cv2.ocl.useOpenCL() and os.sched_getaffinity(0)=={28,29} and not os.getenv('CUDA_VISIBLE_DEVICES'),'CPU only')
    cases,d,h,info,old=inputs()
    blobs=load(cases,info)
    meta=dict(clock='monotonic_ns',cv2=cv2.__version__,numpy=np.__version__,python=platform.python_version(),
              cpu=sorted(os.sched_getaffinity(0)),threads=cv2.getNumThreads(),ranges=RANGES,arms=ARMS,
              bench={s:sha(Path(__file__).with_name(s)) for s in ('transport.py','transport_bench.py')})
    (out/'条件.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False))
    with ThreadPoolExecutor(max_workers=2) as workers,ThreadPoolExecutor(max_workers=1) as coordinator:
        # Warm the two decode workers and postprocessing before collecting any timings.
        warm=next(iter(cases.values()))[:4]
        for arm in 'ABC':replay(workers,coordinator,warm,blobs,arm,-1,'warm')
        with (out/'事件.csv').open('x',encoding='utf-8-sig',newline='') as stream:
            writer=None
            for j,arm in enumerate(ARMS):
                for name,group in cases.items():
                    rows=replay(workers,coordinator,group,blobs,arm,j,name)
                    if writer is None:
                        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    print(j,arm,name,len(rows),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
