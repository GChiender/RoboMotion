"""Sequential pair reader. Raw segments are integrity checked outside the timed loop."""
from pathlib import Path
import json,sys,hashlib,time
import numpy as np
import cv2
from s2r_horizon.optic_extract import (VIS,PRIOR,old,table,read,batches,dump,f,offline,require)
from s2r_horizon.optic import lap_pixels
from .vision import Pair,Observer,look,MS,cheap

EPOCHS={'D1':(4560,4796),'D2':(4803,5048)}
REF='78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6'
HERE=Path(__file__).resolve().parent
PLAN=HERE.parents[2]/'unit_tests/task_p30w_s2r_contactfit/vision/plan.md'


def code():
    return {p.name:f.digest(p) for p in [HERE/'vision.py',HERE/'vision_run.py',HERE/'vision_score.py',PLAN,
                HERE.parent/'s2r_horizon/optic.py',HERE.parent/'s2r_initial/optic.py']}


def source():
    pairs,digests=batches()
    require(digests==json.loads((PRIOR/'片源.json').read_text()),'manifest')
    meta=VIS/'本台图像时序01/frames.jsonl'
    require(f.digest(meta)==REF,'camera stamps')
    return pairs,[json.loads(line) for line in meta.open()]


def frame(r):
    path=f.SOURCE/'同步影像'/r['camera']/('%07d.mjpg'%r['segment'])
    with path.open('rb') as fp:
        fp.seek(r['offset_bytes'])
        buf=fp.read(r['length_bytes'])
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    require(im is not None and im.shape==(360,640) and len(buf)==r['length_bytes'],'bad image')
    return im,hashlib.sha256(buf).hexdigest()


def decode(pair):
    r=pair[0]
    images,digests=zip(*(frame(x) for x in pair))
    def col(k):return tuple(x[k] for x in pair)
    return Pair(r['sequence'],col('board_ns'),col('host_rx_mono_ns'),col('delta_ns'),images),digests


def train(pairs):
    old.validate(PRIOR)
    scale=[];support=[]
    cand=read(PRIOR/'回环候选.csv')
    crossings=[r for r in read(PRIOR/'双路回环.csv') if r['event']=='1' and r['turns']=='1']
    for i,cam in enumerate(f.CAMS):
        end=max(int(r['j'+cam[-1]]) for r in crossings)
        delta=[None]*(end+1)
        prev=None
        for j in range(4572,end+1):
            im,_=frame(pairs[j][i])
            if prev is not None:delta[j]=look(prev,im)[0]
            prev=im
        runs=[]
        for r in crossings:
            a,b=int(r['i']),int(r['j'+cam[-1]])
            w,=[s for s in cand if s['camera']==cam and s['event']=='1' and int(s['i'])==a and int(s['j'])==b and s['agree']=='1']
            q=(int(w['return_ns'])-int(w['left_ns']))/(int(w['right_ns'])-int(w['left_ns']))
            unit=lap_pixels(delta,a,b,q)
            support.append(dict(camera=cam,start=a,end=b,fraction=q,px=unit))
            if unit is not None:runs.append(unit)
        require(len(runs)>=8,'scale '+str([j for j in range(4573,end+1) if delta[j] is None]))
        scale.append(float(np.median(runs))/360)
    return scale,support


def sequence(pairs,meta,start,end,scale,matcher=look):
    observer=Observer(scale,matcher)
    timeline=[];frames=[];cost=[]
    last=0
    for i in range(start,end+1):
        pair=pairs[i]
        rx=max(x['host_rx_mono_ns'] for x in pair)
        begin=time.perf_counter_ns()
        img,digests=decode(pair)
        decoded=time.perf_counter_ns()
        result=observer.push(img)
        stop=time.perf_counter_ns()
        require(img.seq==i and rx==result['rx'] and rx>last,'sequence')
        last=rx
        cost.append(dict(seq=i,start=begin,decode_ns=decoded-begin,compute_ns=stop-decoded,total_ns=stop-begin))
        timeline.append(result)
        for j,(r,h) in enumerate(zip(pair,digests)):
            row=meta[2*i+j]
            require(r['sequence']==row['seq']==i and r['board_ns']==row['board_ns'] and
                r['host_rx_mono_ns']==row['host_ns'] and h==row['sha256'] and
                r['camera']==row['camera']==f.CAMS[j] and r['delta_ns']==row['uncertainty_ns'],'raw')
            frames.append(dict(seq=i,camera=r['camera'],sha256=h,segment=r['segment'],offset=r['offset_bytes'],
                    size=r['length_bytes'],board=r['board_ns'],host=r['host_rx_mono_ns'],
                    v4l2=r['v4l2_mono_ns'],stamp=row['stamp_ns'],uncertainty=r['delta_ns']))
    return timeline,frames,cost


def execute(folder,batch):
    pairs,meta=source()
    dest=folder/batch
    if batch=='D1':
        scale,support=train(pairs)
        dest.mkdir()
        table(dest/'首圈.csv',support)
    else:
        lock=json.loads((folder/'冻结.json').read_text())
        require(lock['code']==code() and lock['visual']==old.LOCK and
          all(f.digest(folder/'D1'/k)==v for k,v in lock['files'].items()),'development changed')
        scale=lock['scale']
        dest.mkdir()
    result,frames,cost=sequence(pairs,meta,*EPOCHS[batch],scale)
    dump(dest/'scale.json',scale)
    for name,data in [('轨迹',result),('来源',frames),('耗时',cost)]:table(dest/(name+'.csv'),data)
    print(scale,len(result),np.percentile([r['total_ns'] for r in cost],[50,95,100])/1.e6)
    for r in result:
        if r['trigger'] or r['held'] or r['state']!='observed':print(*[r[k] for k in ('seq','state','n0','n2','trigger','held','heading','accum','speed')])
    print('consistency',sum(r['consistent'] for r in result),'anchors',sum(r['fix']=='accepted' for r in result))


def fast(folder,batch):
    pairs,meta=source()
    dest=folder/batch/'轻量'
    if batch=='D1':
        old.validate(PRIOR)
        events=read(PRIOR/'纯视觉长转.csv')
        scales=[float(r['px_per_turn'])/360 for r in events if r['event']=='1']
    else:
        verify(folder)
        scales=json.loads((folder/'D1/轻量/scale.json').read_text())
    result,frames,cost=sequence(pairs,meta,*EPOCHS[batch],scales,cheap)
    dest.mkdir()
    require(all(str(row['sha256'])==meta['sha256'] for row,meta in zip(frames,read(dest.parent/'来源.csv'),strict=True)),'same source')
    dump(dest/'scale.json',scales)
    table(dest/'轨迹.csv',result);table(dest/'耗时.csv',cost)
    print('fast px',scales,len(result),np.percentile([r['total_ns'] for r in cost],[50,95,100])/1.e6)
    for r in result:
        if r['trigger'] or r['held'] or r['state']!='observed':print(*[r[k] for k in ('seq','state','n0','n2','trigger','held','heading','accum','speed')])
    print('consistency',sum(r['consistent'] for r in result),'anchors',sum(r['fix']=='accepted' for r in result))


def verify(folder):
    lock=json.loads((folder/'冻结.json').read_text())
    require(lock['code']==code() and lock['visual']==old.LOCK and all(
        f.digest(folder/'D1'/k)==v for k,v in lock['files'].items()),'development changed')


if __name__=='__main__':
    offline()
    root=Path(sys.argv[1])
    split=sys.argv[2]
    if len(sys.argv)==3:execute(root,split)
    fast(root,split)
