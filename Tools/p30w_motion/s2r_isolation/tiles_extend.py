"""Post-failure challenge. Old clips and fresh D windows kept separate."""
from collections import defaultdict
from pathlib import Path
import sys
import cv2,numpy as np
from .tiles_source import setup,sources,timings,image,LEDGER,MODES,triplets
from .tiles_run import THRESHOLD,variant
from .tiles_windows import event
from .tiles import cells
from .tiles_extra import earliest,exact
from .tiles_summary import timestamps,board_span
from s2r_interleave.repeat_source import data_d,verify_window,PINS
from s2r_interleave.repeat_sim import ROOT,rows,digest,check,write
from s2r_interleave.repeat_real import resize

def fresh(folder):
    master=ROOT/'备份/全场母源.npz'
    check(digest(master)==PINS[master],'master')
    _,_,sensors=data_d(28864033771)
    notes=[]
    for start in [120,180,240,300,360]:
        begin=int(sensors[0][0])+start*10**9
        r=verify_window('D',(begin,begin+28864033771),sensors)
        good=(r['imu_peak']<=.02 and r['cmd_peak']==0 and r['imu_gap_ms']<10 and
              r['cmd_gap_ms']<100 and r['state_gap_ms']<4)
        notes.append(dict(start=start,valid=int(good),used=int(start==120),**r,master_sha256=PINS[master]))
    check(notes[0]['valid'],'frozen selection')
    write(folder/'备选.csv',notes)
    index=rows(LEDGER)
    for cam in ['video2','video0']:
        seq=[{k:int(r[k]) if k!='sha256' else r[k] for k in
              ('seq','raw_ns','host_ns','board_ns','offset','length','segment','sha256')}
             for r in index if r['camera']==cam and notes[0]['begin_ns']<=int(r['board_ns'])<=notes[0]['end_ns']]
        yield 'D_'+cam,'fresh',seq

def altered(seq,kind,q):
    if kind in ('random_live','random_fixed'):
        for j in range(6):
            ok,b=cv2.imencode('.jpg',seq[j if kind=='random_live' else 0],[cv2.IMWRITE_JPEG_QUALITY,int(q[j])])
            check(ok,'JPEG')
            yield cv2.imdecode(b,cv2.IMREAD_COLOR)
    else:yield from variant(seq,kind)

def run(folder):
    setup()
    check(digest(folder/'阈值.csv')==THRESHOLD,'threshold')
    limits={r['mode']:tuple(float(r[c]) for c in ['median_limit','local_limit']) for r in rows(folder/'阈值.csv')}
    clock=timestamps()
    from itertools import chain
    data=[];ledger=[];groups=defaultdict(list)
    for stream,part,table in chain(sources(),fresh(folder)):
        print('extra',stream,part,len(table),flush=True)
        split='fresh_D' if part=='fresh' else ('B' if stream.startswith('B') else 'turn_D' if part!='low' else 'low_D')
        for j in range(0,len(table)-5,6):
            meta=table[j:j+6]
            seq=[image(stream,r)[1] for r in meta]
            t=timings(meta)
            first=t[0][0]
            actual=[clock[stream,m[0]] for m in t]
            rng=np.random.default_rng([1029,first,int(stream[-1]),int(stream[0]=='D')])
            q=rng.choice(np.arange(32,97),6,replace=False)
            kinds=['original']
            if j%24==0:kinds+=['bottom','center','nonmonotonic','random_fixed','random_live']
            if part=='fresh':
                kinds+=['different','partial']
                ledger.extend(meta)
            for name in kinds:
                altered_frames=list(altered(seq,name,q))
                for mode in MODES:
                    ims=altered_frames if mode=='raw' else [resize(a) for a in altered_frames]
                    feats=[cells(im,mode) for im in ims]
                    scores=triplets(meta,feats)
                    check(len(scores)==4,'continuous')
                    normal=event(t,scores,limits[mode])
                    match=earliest(feats,t,limits[mode])
                    patch=next((i for i in range(2,6) if exact(*ims[i-2:i+1])),None)
                    first_hit=min((x for x in [match[0] if match else None,patch] if x is not None),default=None)
                    found=first_hit is not None
                    frame=first_hit+1 if found else None
                    dq,_,bounded=board_span(actual,frame)
                    check(not normal['found'] or (found and frame<=normal['frame']),'no lost marker')
                    row=dict(split=split,stream=stream,part=part,first=first,last=t[5][0],kind=name,mode=mode,
                           original_method=normal['found'],exploratory=int(found),extra=int(found)-normal['found'],
                           exact_frame=patch+1 if patch else None,
                           triple='-'.join(str(k+1) for k in (match[1],match[2],match[0])) if match else '',
                           frame=frame,board_ms=dq,board250=bounded,host_ms=(t[first_hit][2]-t[0][2])/1e6 if found else None,
                           random_q='-'.join(map(str,q)) if name.startswith('random') else '')
                    data.append(row)
                    groups[split,name,mode].append(row)
    summary=[]
    for (split,name,mode),group in groups.items():
        values=[r['board_ms'] for r in group if r['exploratory']]
        summary.append(dict(split=split,kind=name,mode=mode,n=len(group),
               primary=sum(r['original_method'] for r in group),additional=sum(r['extra'] for r in group),
               exploratory=len(values),board250=sum(r['board250'] for r in group),
               p50_ms=float(np.median(values)) if values else None,
               p95_ms=float(np.percentile(values,95)) if values else None))
    write(folder/'追加明细.csv',data)
    write(folder/'追加汇总.csv',summary)
    write(folder/'追加序号.csv',[dict(stream=group,**r) for group,part,table in fresh_ledger(folder) for r in table])
    print('additional records',len(data),'new frames scored',len(ledger))

def fresh_ledger(folder):
    r=rows(folder/'备选.csv')[0]
    index=rows(LEDGER)
    for cam in ('video2','video0'):
        yield 'D_'+cam,'fresh',[{k:x[k] for k in ['seq','board_ns','sha256']} for x in index
              if x['camera']==cam and int(r['begin_ns'])<=int(x['board_ns'])<=int(r['end_ns'])]

if __name__=='__main__':
    run(Path(sys.argv[1]))
