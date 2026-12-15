"""Static real-camera data and counterexamples. Holds no pixel files on disk."""
import sys
from hashlib import sha256
import cv2
import numpy as np
from .repeat import MS,first_cycle,flat_residual
from .repeat_source import B,D,PINS,streams
from .repeat_sim import check,write,HERE
from s2r_unified.real_long import extended

def key(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()

def resize(im):
    return cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA)

def frame(f,meta,session):
    with f.open('rb') as stream:
        stream.seek(meta['offset'])
        packet=stream.read(meta['length'])
    h=sha256(packet).hexdigest()
    check(len(packet)==meta['length'] and packet.startswith(b'\xff\xd8') and packet.endswith(b'\xff\xd9') and
          (session=='B' or h==meta['sha256']),'JPEG identity')
    image=cv2.imdecode(np.frombuffer(packet,dtype=np.uint8),cv2.IMREAD_COLOR)
    check(image.shape==((480,640,3) if session=='B' else (720,1280,3)),'RGB size')
    return h,image

def cycle_test(label,group):
    """The same six metadata slots for original, identical content, and recoding challenges."""
    seq=[r['seq'] for r,_,_ in group]
    stamps=[r['stamp_ns'] for r,_,_ in group]
    host=[r['rx_ns'] for r,_,_ in group]
    src=group[0][1]
    def fixed(quality):
        ok,encoded=cv2.imencode('.jpg',src,[cv2.IMWRITE_JPEG_QUALITY,quality])
        check(ok,'JPEG synthetic')
        rgb=cv2.imdecode(encoded,cv2.IMREAD_COLOR)
        return key(rgb),key(resize(rgb))
    def partial(x):
        cutoff=3*src.shape[0]//4
        out=np.concatenate([src[:cutoff],x[cutoff:]],axis=0)
        return key(out),key(resize(out))
    normal=[(r['rgb'],r['area']) for r,_,_ in group]
    versions={'original':normal,'fixed':[normal[0]]*6,'one_encode':[fixed(85)]*6,
              'cycle3':[fixed(q) for q in (70,85,95,70,85,95)],
              'different':[fixed(q) for q in (70,76,80,85,90,95)],
              'partial':[partial(x) for _,x,_ in group]}
    for kind,signatures in versions.items():
        rgb,area=zip(*signatures)
        full=first_cycle(seq,stamps,rgb)
        small=first_cycle(seq,stamps,area)
        check(full in (None,5) and small in (None,5),'minimum length')
        yield dict(stream=label,seq=seq[0],last=seq[-1],kind=kind,
                 span_ms=(stamps[-1]-stamps[0])/MS,host_span_ms=(host[-1]-host[0])/MS,
                 full=int(full is not None),mini=int(small is not None),
                 full_period=extended(rgb),mini_period=extended(area))

def check_one(session,camera,table):
    folder=(B if session=='B' else D)/'同步影像'/camera
    label=session+'_'+camera
    for name in ['host_ns','raw_ns','board_ns','seq']:
        check(np.all(np.diff([r[name] for r in table])>0),name)
    check(np.all(np.diff([r['seq'] for r in table])==1) and
         np.max(np.diff([r['raw_ns'] for r in table]))<150*MS,'recording gap')
    group=[];observed=[];injected=[]
    prev_gray=prev_area=None
    for meta in table:
        h,im=frame(folder/f"{meta['segment']:07d}.mjpg",meta,session)
        small=resize(im)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        cropped=im[60:-60] if session=='B' else im
        out=dict(stream=label,seq=meta['seq'],stamp_ns=meta['raw_ns'],board_ns=meta['board_ns'],
            rx_ns=meta['host_ns'],dequeue_ms=(meta['dequeue_ns']-meta['raw_ns'])/MS,jpeg=h,rgb=key(im),area=key(small),
            crop=key(resize(cropped)),gray96=key(resize(gray)),flat_mae=None,changed=None,area_mae=None)
        if prev_area is not None:
            out['flat_mae']=flat_residual(prev_gray,gray)
            out['changed']=int(np.any(small!=prev_area,axis=2).sum())
            out['area_mae']=float(np.abs(small.astype('i2')-prev_area).mean())
        prev_gray,prev_area=gray,small
        observed.append(out)
        group.append((out,im,small))
        if len(group)==6:
            injected.extend(cycle_test(label,group))
            group.clear()
    ts=[r['stamp_ns'] for r in observed]
    rx=[r['rx_ns'] for r in observed]
    summary=dict(stream=label,n=len(observed),first=observed[0]['seq'],last=observed[-1]['seq'],
                 elapsed_ms=(ts[-1]-ts[0])/MS,span6_ms=np.median(np.subtract(ts[5:],ts[:-5]))/MS,
                 host6_ms=np.median(np.subtract(rx[5:],rx[:-5]))/MS)
    for col in ('jpeg','rgb','area','crop','gray96'):
        v=[r[col] for r in observed]
        summary[col+'_equal2']=sum(x==y for x,y in zip(v,v[1:]))
        summary[col+'_period']=sum(bool(extended(v[max(0,k-10):k+1])) for k in range(len(v)))
    for col in ('flat_mae','area_mae','changed'):
        v=[r[col] for r in observed if r[col] is not None]
        summary[col+'_n']=len(v)
        for name,q in [('min',0),('median',50),('p95',95)]:
            summary[col+'_'+name]=float(np.percentile(v,q)) if v else None
    return summary,observed,injected

def run():
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    observations=[];faults=[];sources=[];overview=[]
    for session,summary,tables in streams():
        check(summary['imu_peak']<=.02 and summary['cmd_peak']==0 and summary['imu_gap_ms']<10 and
              summary['cmd_gap_ms']<100 and summary['state_gap_ms']<4,'motion scope')
        sources.append(summary)
        for camera,table in zip(('video2','video0'),tables):
            row,r,f=check_one(session,camera,table)
            print(row,flush=True)
            overview.append(row)
            observations.extend(r)
            faults.extend(f)
    check(len(observations)==1440 and len(faults)==1440,'window count')
    summary=[]
    for stream in [row['stream'] for row in overview]:
        for kind in ('original','fixed','one_encode','cycle3','different','partial'):
            x=[row for row in faults if row['stream']==stream and row['kind']==kind]
            summary.append(dict(stream=stream,kind=kind,windows=len(x),full=sum(r['full'] for r in x),
               mini=sum(r['mini'] for r in x),host_p50_ms=np.median([r['host_span_ms'] for r in x]),
               host_max_ms=max(r['host_span_ms'] for r in x)))
    return {'实拍':overview,'逐帧':observations,'静止':sources,'注入':faults,'对照':summary,
            '来源':[dict(file=str(f),sha256=h) for f,h in PINS.items()]}

if __name__=='__main__':
    for name,items in run().items():write(HERE/('正式/'+name+'.csv'),items)
