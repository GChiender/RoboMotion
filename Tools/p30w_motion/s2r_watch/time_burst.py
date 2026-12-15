"""Retrospective interval comparison on the same board clock. Never used for admission."""
import numpy as np
from .time_bound import MS
from .time_source import require,save

def phase(dq,at):
    """Pair index and within-period time. Exclude the unfinished last period."""
    if len(dq)<2 or np.any(np.diff(dq)<=0):
        raise ValueError('dequeue order')
    i=np.searchsorted(dq,at,side='right')-1
    valid=(i>=0)&(i<len(dq)-1)
    return i,np.where(valid,at-dq[np.maximum(i,0)],-1)

def summary(paths,items,folder):
    pairs=np.array([r['v4l2_ns']+r['dequeue_ns']for r in items],dtype='i8').reshape(-1,2)
    dq=pairs.min(axis=1)
    stats=[];events=[]
    for k,(seq,x,cb,kernel,wall,mono,mother) in paths.items():
        i,z=phase(dq,cb[1:])
        valid=z>=0
        first=(z>=0)&(z<20*MS)
        contrast=(z>=50*MS)&(z<70*MS)
        dc=np.diff(cb);dk=np.diff(kernel);dm=np.diff(mono)
        delta=dk-dc
        segments={'all':valid,'before':valid&(i<4473),'main':valid&(i>=4473)&(i<=5048),'after':valid&(i>5048)}
        bins={'total':valid,'first20':first,'shift50':contrast,'other':valid&~first&~contrast}
        require(valid.all() and np.all((first.astype(int)+contrast+bins['other'])==1),'bins')
        for group,inside in segments.items():
            for bucket,mask in bins.items():
                ids=inside&mask
                require(ids.any(),'empty')
                stats.append(dict(topic=k,segment=group,phase=bucket,n=int(ids.sum()),
                    cycles=int(len(np.unique(i[ids]))),gt4=int((delta[ids]>4*MS).sum()),
                    gt10=int((delta[ids]>10*MS).sum()),gt10_cycles=int(len(np.unique(i[ids&(delta>10*MS)]))),
                    kernel_gap20=int((dk[ids]>20*MS).sum()),application_gap20=int((dm[ids]>20*MS).sum()),
                    callback_gap20=int((dc[ids]>20*MS).sum()),max_ns=int(delta[ids].max())))
        for j in np.flatnonzero(valid&((delta>4*MS)|(dm>20*MS)|(dk>20*MS))):
            events.append(dict(topic=k,seq=seq[j+1],camera_seq=i[j],phase_ns=z[j],
                first_cam=2*int(np.argmin(pairs[i[j]])),board_gap_ns=x[j+1]-x[j],callback_gap_ns=dc[j],
                kernel_gap_ns=dk[j],application_gap_ns=dm[j],excess_ns=delta[j],
                off_ns=wall[j+1]-kernel[j+1]))
    save(folder/'突增.csv',events)
    save(folder/'相位.csv',stats)
