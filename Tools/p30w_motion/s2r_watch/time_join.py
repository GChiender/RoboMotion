"""Pair the same packets across paths and decompose differences of elapsed times."""
from bisect import bisect_right,bisect_left
from pathlib import Path
import numpy as np
from .time_source import SOURCE,require,save
from .time_bound import MS,WIDTH,cut
import json

def basic(paths,streams):
    out=[]
    for key,(seq,x,cb,kernel,wall,mono,mother) in paths.items():
        good=mother>0
        missing=x[~good]
        start,end=streams[key][0][0],streams[key][0][-1]
        lag=mother[good]-mono[good]
        out.append(dict(topic=key,n=len(x),first_seq=int(seq[0]),last_seq=int(seq[-1]),
            matched=int(good.sum()),before=int((missing<start).sum()),after=int((missing>end).sum()),
            unmatched_inside=int(((missing>=start)&(missing<=end)).sum()),
            board_gap_ns=int(np.diff(x).max()),callback_gap_ns=int(np.diff(cb).max()),
            kernel_gap_ns=int(np.diff(kernel).max()),read_gap_ns=int(np.diff(mono).max()),
            board_delta_ns=int(np.ptp(x-cb)),host_delta_ns=int(np.ptp(wall-mono)),
            callback_to_kernel_offset_range_ns=int(np.ptp(kernel-cb)),
            application_p99_ns=int(np.percentile(wall-kernel,99)),application_max_ns=int((wall-kernel).max()),
            simultaneous_min_ns=int(np.min(lag)),simultaneous_median_ns=int(np.median(lag)),
            simultaneous_max_ns=int(np.max(lag)),simultaneous_p99_ns=int(np.percentile(lag,99)),
            above_20ms=int((np.diff(mono)>20*MS).sum())))
    return out

def span(paths,frames):
    """Retrospective only, never an input to the feasibility calculation."""
    output=[]
    for key,(seq,x,cb,kernel,wall,mono,mother) in paths.items():
        indices=np.searchsorted(x,[r['board_ns'] for r in frames[::2]],side='right')-1
        for i in range(len(indices)-23):
            a,b=map(int,indices[[i,i+23]])
            if a<0 or b<=a or not mother[a] or not mother[b]:continue
            def dt(v):return int(v[b])-int(v[a])
            windows=slice(a,b+1)
            f,g=frames[i*2],frames[i*2+46]
            require(x[a]==f['refs'][key]['stamp_ns'] and x[b]==g['refs'][key]['stamp_ns'],'different endpoint')
            require(mother[a]==f['refs'][key]['host_ns'] and mother[b]==g['refs'][key]['host_ns'],'different packet')
            rec=dict(topic=key,start_seq=i,end_seq=i+23,first_edge=seq[a],last_edge=seq[b],
                n=b-a+1,matched=int((mother[windows]>0).sum()),board_ns=dt(x),callback_ns=dt(cb),
                kernel_ns=dt(kernel),wall_ns=dt(wall),mono_ns=dt(mono),primary_ns=dt(mother),
                initial_ns=dt(cb)-dt(x),middle_ns=dt(kernel)-dt(cb),userspace_ns=dt(wall)-dt(kernel),
                host_basis_ns=dt(mono)-dt(wall),two_paths_ns=dt(mother)-dt(mono),
                primary_minus_board_ns=dt(mother)-dt(x),
                board_max_gap_ns=int(np.diff(x[windows]).max()),host_max_gap_ns=int(np.diff(mono[windows]).max()),
                kernel_max_gap_ns=int(np.diff(kernel[windows]).max()))
            require(sum(rec[k]for k in ('initial_ns','middle_ns','userspace_ns','host_basis_ns','two_paths_ns'))==
                    rec['primary_minus_board_ns'],'decomposition')
            output.append(rec)
    return output

def cover(frames,streams):
    out=[]
    cameras={}
    for cam in ['video0','video2']:
        raw=[json.loads(line) for n in range(1,10)for line in (SOURCE/'同步影像'/cam/('%07d.jsonl'%n)).open()]
        cameras[cam]=raw
    for i,v in enumerate(frames):
        t=v['board_ns'];rx=v['host_ns'];cam=v['camera'];seq=v['seq']
        src=cameras[cam][seq]
        check={}
        for key,(x,y,*_) in streams.items():
            end=cut(x,y,t,rx)
            start=bisect_left(x,t-WIDTH)
            j=min(range(start,end),key=lambda k:y[k]-x[k])
            check[key]=(y[j]-x[j],t-x[j])
            require(v['anchors'][key]==t+check[key][0],'anchor')
        check['camera']=(rx-t-v['dequeue_ns'],0)
        best=min(check,key=lambda k:check[k][0])
        earlier=min(y[j]-x[j] for x,y,*_ in streams.values()
                    for j in range(bisect_left(x,t-100*MS),cut(x,y,t,rx)))
        mapping=t+check[best][0]
        require(mapping==v['stamp_ns'],'minimum offset')
        row=dict(camera=cam,seq=seq,source=best,anchor_age_ns=check[best][1],
            stamp_ns=mapping,v4l2_ns=v['v4l2_ns'],board_ns=t,rx_ns=rx,host_wall_ns=src['host_rx_unix_ns'],
            board_basis_ns=t-v['v4l2_ns'],host_basis_ns=src['host_rx_unix_ns']-rx,
            rolling_ns=mapping-t,short_minus_original_ns=min(earlier,check['camera'][0])-check[best][0],
            v4l2_gap_ns=v['v4l2_ns']-frames[i-2]['v4l2_ns'] if i>=2 else 0,
            rx_gap_ns=rx-frames[i-2]['host_ns'] if i>=2 else 0,
            dequeue_ns=v['dequeue_ns'],rx_after_mapping_ns=rx-mapping)
        require(row['short_minus_original_ns']>=0,'history')
        out.append(row)
    return out

def maps(records):
    spans=[]
    for i,r in enumerate(records[46:]):
        prev=records[i]
        def diff(name):return r[name]-prev[name]
        row=dict(camera=r['camera'],start_seq=prev['seq'],last_seq=r['seq'],
             v4l2_ns=diff('v4l2_ns'),board_basis_ns=diff('board_basis_ns'),anchor_ns=diff('rolling_ns'),
             mapping_ns=diff('stamp_ns'),host_ns=diff('rx_ns'),wall_ns=diff('host_wall_ns'),
             change_ns=diff('stamp_ns')-diff('v4l2_ns'),rx_residual_ns=diff('rx_after_mapping_ns'),
             host_basis_ns=diff('host_basis_ns'),raw_vs_v4l2_ns=diff('rx_ns')-diff('v4l2_ns'))
        require(row['change_ns']==row['board_basis_ns']+row['anchor_ns'] and
                row['raw_vs_v4l2_ns']==row['change_ns']+row['rx_residual_ns'],'difference identity')
        spans.append(row)
    return spans
