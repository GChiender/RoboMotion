"""Read only the verified image bytes and locked visual event windows."""
from pathlib import Path
import functools,sys,json,hashlib
import numpy as np
import cv2
from s2r_initial import optic_score as old
from s2r_initial.optic import table,batches,offline,f
from s2r_initial.optic_lock import read
from . import optic as op

VIS=f.LAB/'P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉'
PRIOR=VIS/'转向回环01'


def require(ok,why):
    if not ok:raise ValueError(why)


def dump(p,v):
    with p.open('x') as fp:json.dump(v,fp,indent=2,ensure_ascii=False,allow_nan=False)


def d1scale(cam,feature):
    # Bracket the first full visual lap independently for each camera.
    lookup={(r['camera'],int(r['i']),int(r['j'])):r for r in read(PRIOR/'回环候选.csv')
            if r['event']=='1' and r['agree']=='1'}
    pairs=[(int(r['i']),int(r['j'+cam[-1]])) for r in read(PRIOR/'双路回环.csv')
           if r['event']=='1' and r['turns']=='1']
    require(len(pairs)==26,'first lap')
    delta=[None]*(max(j for i,j in pairs)+1)
    data=[]
    for k in range(min(i for i,j in pairs)+1,len(delta)):
        dx,n,ok=op.matches(feature(k-1),feature(k))
        if ok:delta[k]=dx
        data.append(dict(camera=cam,seq=k,pixels=dx,inliers=n))
    support=[]
    for i,j in pairs:
        q=lookup[cam,i,j]
        fraction=(int(q['return_ns'])-int(q['left_ns']))/(int(q['right_ns'])-int(q['left_ns']))
        u=op.lap_pixels(delta,i,j,fraction)
        support.append(dict(camera=cam,i=i,j=j,fraction=fraction,length=u))
    valid=[row['length'] for row in support if row['length'] is not None]
    require(len(valid)>=8,'not enough direct scale windows '+cam+' '+str([q['seq'] for q in data if q['pixels'] is None]))
    return float(np.median(valid))/360,support,data


def extract(out,batch):
    old.validate(PRIOR)
    require(batch in ('D1','D2'),'batch')
    if batch=='D2':
        verify(out)
    pairs,hashes=batches()
    require(json.loads((PRIOR/'片源.json').read_text())==hashes,'source')
    dest=out/batch
    dest.mkdir()
    metrics=[];seen=[];support=[];flow=[]
    scales={} if batch=='D1' else json.loads((out/'D1/scale.json').read_text())
    for side,cam in enumerate(f.CAMS):
        oldrows=read(PRIOR/(cam+'.csv'))
        @functools.lru_cache(maxsize=150)
        def feature(k):
            require((4560<=k<=4796 if batch=='D1' else 4803<=k<=5043),'split')
            r=pairs[k][side]
            require(r['camera']==cam and r['sequence']==k and not r['faults'] and
                    int(oldrows[k]['board_ns'])==r['board_ns'],'frame')
            fn=f.SOURCE/'同步影像'/cam/('%07d.mjpg'%r['segment'])
            with fn.open('rb') as fp:
                fp.seek(r['offset_bytes'])
                data=fp.read(r['length_bytes'])
            require(len(data)==r['length_bytes'] and data[:2]==b'\xff\xd8' and data[-2:]==b'\xff\xd9','raw')
            seen.append(dict(camera=cam,seq=k,segment=r['segment'],offset=r['offset_bytes'],
                  length=len(data),sha256=hashlib.sha256(data).hexdigest(),board_ns=r['board_ns'],
                  mono_ns=r['v4l2_mono_ns'],host_ns=r['host_rx_mono_ns']))
            v=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
            return op.features(v)
        if batch=='D1':
            scales[cam],a,b=d1scale(cam,feature)
            support.extend(a)
            flow.extend(b)
        for event in read(PRIOR/'纯视觉长转.csv'):
            e=int(event['event'])
            if old.group(e)!=batch or event['camera']!=cam:continue
            segments=list(op.phases(int(event['first']),int(event['last']),e))
            if e in [2,4]:segments.append(('roundtrip',4570 if e==2 else 4813,segments[4][2]))
            for phase,i,j in segments:
                a=int(oldrows[i]['board_ns'])
                b=int(oldrows[j]['board_ns'])
                dx,n,ok=op.matches(feature(i),feature(j))
                coarse=sum(float(v['dx']) for v in oldrows[i+1:j+1])*360/float(event['px_per_turn'])
                local=None;est=None
                status='weak'
                if ok:
                    local=dx/scales[cam]
                    try:est=op.unwrap(coarse,local)
                    except ValueError:status='alias'
                    else:status='large' if abs(local)>20 else 'ok'
                metrics.append(dict(camera=cam,event=e,phase=phase,i=i,j=j,t0=a,t1=b,
                                    coarse=coarse,pixels=dx,n=n,local=local,angle=est,status=status))
        feature.cache_clear()
    if batch=='D1':
        table(dest/'首圈.csv',support)
        table(dest/'标尺位移.csv',flow)
    dump(dest/'scale.json',scales)
    table(dest/'来源.csv',seen)
    table(dest/'端点.csv',metrics)
    print(scales,len(seen))
    for r in metrics:
        if not r['phase'].startswith('after'):print(r['camera'],r['event'],r['phase'],r['n'],r['status'],r['angle'])


def hashes(out):
    return {p.name:f.digest(p) for p in sorted((out/'D1').iterdir())}


def verify(out):
    snap=json.loads((out/'冻结.json').read_text())
    require(snap['files']==hashes(out) and snap['code']==code(),'changed D1')


def code():
    root=Path(__file__).resolve().parent
    return {p.name:f.digest(p) for p in (root/'optic.py',root/'optic_extract.py',root/'optic_score.py',
                root.parents[2]/'unit_tests/task_p30w_s2r_horizon/optic/plan.md')}


if __name__=='__main__':
    offline()
    extract(Path(sys.argv[1]),sys.argv[2])
