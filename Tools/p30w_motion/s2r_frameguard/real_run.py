"""Offline controls and paired fault injection. Aggregate metrics only."""
import os
import sys
import json
import csv
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from .real_source import (source,byte_check,paired,states,distances,groups,LANES,MJPG,DB,SETS)
from .real import alarms,RULES,simulated

STEPS=20


def observed(name,pairs,seq,state,edges):
    flags=alarms(seq,edges)
    for kind in ['all','quiet','turn','yaw','other','unknown']:
        ok=(state!='gap') if kind=='all' else (state==kind)
        if not ok.any():
            continue
        for rule,hit in zip(RULES,flags.transpose(2,0,1)):
            v=hit[ok]
            yield dict(run=name,state=kind,rule=rule,windows=int(ok.sum()),
                       front=int(v[:,0].sum()),rear=int(v[:,1].sum()),
                       either=int(v.any(axis=1).sum()),both=int(v.all(axis=1).sum()))


def donors(seq,state,pairs,limit=8):
    t=np.array([max(a.mono,b.mono) for a,b in pairs])
    for kind in ['quiet','turn','yaw','other']:
        ids=[]
        i=0
        while i+STEPS<len(seq):
            end=i+STEPS
            if (seq[end]-seq[i]==STEPS and np.all(state[i+2:end+1]==kind)
                and np.max(np.diff(t[i:end+1]))<150_000_000):
                ids.append(i)
                i=end+1
            else:
                i+=1
        if ids:
            for j in np.linspace(0,len(ids)-1,num=min(limit,len(ids)),dtype=int):
                yield kind,ids[j]


def reserve(first,all_donors):
    used={j for _,i in first for j in range(i,i+STEPS+1)}
    extra=[]
    for kind,i in all_donors:
        if kind!='turn' or (kind,i) in first:
            continue
        idx=range(i,i+STEPS+1)
        if used.intersection(idx):
            raise ValueError('overlap')
        used.update(idx)
        extra.append((kind,i))
    return extra


def inject(name,seq,state,pairs,edges,table,windows,selected=None):
    if selected is None:
        selected=donors(seq,state,pairs)
    for kind,i in selected:
        section=slice(i,i+STEPS+1)
        times=np.array([max(a.mono,b.mono) for a,b in pairs[section]])
        windows.append(dict(run=name,state=kind,seq=int(seq[i]),last=int(seq[i+STEPS]),
                            elapsed_ms=round((times[-1]-times[0])/1e6,3)))
        synth=[simulated(row.data(),STEPS) for row in pairs[i]]
        for fault in ['copy','comment','Q85','Qcycle']:
            for target,lanes in [('front',[0]),('rear',[1]),('both',[0,1])]:
                changed=edges[i:i+STEPS].copy()
                for lane in lanes:
                    changed[:,lane]=synth[lane][fault]
                flags=alarms(seq[section],changed)
                for rule,hit in zip(RULES,flags.transpose(2,0,1)):
                    indices=np.flatnonzero(hit[:,lanes].all(axis=1))
                    non=bool(len(lanes)==1 and hit[:,1-lanes[0]].any())
                    for key in [(name,kind),('all','all')]:
                        row=table[(*key,fault,target,rule)]
                        row['n']+=1
                        row['either']+=int(hit.any())
                        row['both']+=int(hit.all(axis=1).any())
                        row['other_lane']+=int(non)
                        if len(indices):
                            j=int(indices[0])
                            row['first'].append(j)
                            row['delay'].append((times[j]-times[1])/1e6)


def summarize(table):
    for (name,kind,fault,target,rule),x in table.items():
        triggers=x['first']
        yield dict(run=name,state=kind,fault=fault,target=target,rule=rule,
                   episodes=x['n'],detected=len(triggers),either=x['either'],both=x['both'],
                   other_lane=x['other_lane'],
                   first_replaced_index_p50=float(np.median(triggers)) if triggers else '',
                   delay_ms_p50=round(float(np.median(x['delay'])),3) if triggers else '',
                   delay_ms_max=round(float(max(x['delay'])),3) if triggers else '')


def run(dest):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    dest.mkdir(exist_ok=True)
    if list(dest.iterdir()):
        raise ValueError('output must be empty')
    full,alerts,windows,stats,ranges=[],[],[],[],[]
    table=defaultdict(lambda:dict(n=0,either=0,both=0,other_lane=0,first=[],delay=[]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k in 'SDC':
            print(k,'hash sources',flush=True)
            streams,db=source(k)
            for (name,boot),raw in streams.items():
                full.extend(byte_check(name,raw))
                pairs=paired(name,raw)
                seq=np.array([a.seq for a,b in pairs])
                state=states(db,boot,pairs,seq)
                print(name,len(seq),np.unique(state,return_counts=True),flush=True)
                edges=distances(pairs,seq,pool)
                for ii in groups(seq):
                    ranges.append(dict(run=name,start=int(seq[ii[0]]),end=int(seq[ii[-1]]),pairs=len(ii)))
                alerts.extend(observed(name,pairs,seq,state,edges))
                for lane,side in enumerate(LANES):
                    v=edges[np.diff(seq)==1,lane,:]
                    p=np.percentile(v[:,3],[0,5,50,95])
                    stats.append(dict(run=name,side=side,common=len(set(raw[0])&set(raw[1])),decoded=len(seq),
                                  edges=len(v),same_jpeg=int(v[:,0].sum()),same_pixel=int(v[:,1].sum()),
                                  same_rgb96=int(v[:,2].sum()),mad_min=round(p[0],5),mad_p05=round(p[1],5),
                                  mad_p50=round(p[2],5),mad_p95=round(p[3],5)))
                    print(stats[-1],flush=True)
                inject(name,seq,state,pairs,edges,table,windows)
    stress=list(summarize(table))
    for title,rows in [('全量字节',full),('解码对照',stats),('解码范围',ranges),('原场告警',alerts),
                       ('注入窗口',windows),('注入对照',stress)]:
        with (dest/(title+'.csv')).open('x',encoding='utf-8',newline='') as fd:
            w=csv.DictWriter(fd,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    result=dict(mjpg_pin=MJPG,db_pin=DB,metadata={k:SETS[k] for k in MJPG},
                numpy=np.__version__,opencv=cv2.__version__,all_frames=sum(r['frames'] for r in full),
                jpeg_edges=sum(r['edges'] for r in full),same_jpeg=sum(r['same_jpeg'] for r in full),
                decoded_pairs=sum(r['pairs'] for r in ranges),donors=len(windows),episodes=len(windows)*12,
                observed=[a for a in alerts if a['state']=='all'],
                synthetic=[a for a in stress if a['state']=='all'])
    (dest/'汇总.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def extra_turn(dest):
    """D-only extension. Original eight injection windows and other original donors are excluded."""
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    opens,db=source('D')
    ((name,boot),raw),=opens.items()
    pairs=paired(name,raw)
    seq=np.array([a.seq for a,b in pairs])
    state=states(db,boot,pairs,seq)
    first=list(donors(seq,state,pairs))
    with (dest/'注入窗口.csv').open() as f:
        old=[(r['state'],int(r['seq'])) for r in csv.DictReader(f) if r['run']==name]
    if [(kind,int(seq[i])) for kind,i in first]!=old:
        raise ValueError('donor plan drift')
    selected=reserve(first,list(donors(seq,state,pairs,limit=len(seq))))
    table=defaultdict(lambda:dict(n=0,either=0,both=0,other_lane=0,first=[],delay=[]))
    edges=np.full((len(seq)-1,2,4),np.nan)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for kind,i in selected:
            w=slice(i,i+STEPS+1)
            edges[i:i+STEPS]=distances(pairs[w],seq[w],pool)
    windows=[]
    inject(name,seq,state,pairs,edges,table,windows,selected)
    rows=[r for r in summarize(table) if r['run']==name and r['rule'] in ('mad050','pixel')]
    for title,values in [('D追加转动窗口',windows),('D追加转动对照',rows)]:
        with (dest/(title+'.csv')).open('x',encoding='utf-8',newline='') as fd:
            writer=csv.DictWriter(fd,fieldnames=list(values[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(values)


if __name__=='__main__':
    run(Path(sys.argv[1]))
    extra_turn(Path(sys.argv[1]))
