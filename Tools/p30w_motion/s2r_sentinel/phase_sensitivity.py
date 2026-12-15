"""A posteriori sensitivity of the prefix check to *command* timing assumptions."""
import numpy as np
from s2r_clock import edge as e
from s2r_recovery import time_replay as q
from s2r_visibility.brake_clock import report
from . import phase_math as m

DELAYS=(0.,1.,2.,3.,4.,5.,5.5,6.,7.,8.,9.,10.)
OFFSETS=np.arange(-40,41)*.25
WINDOWS=((-1990,-1010),(-990,-20))


def curves(t,state,clock,commands,baseline):
    # Use full 16-axis schema for the identical gain/clipping path, score only wheels.
    preds=[]
    pre=clock<0
    for d in DELAYS:
        i=m.observation(t,clock[pre],d)
        preds.append(report(commands[i],state)[:,12:])
    np.testing.assert_array_equal(preds[DELAYS.index(5.5)],baseline[:,12:])
    x=np.hstack(preds)
    y=np.tile(state[:,12:,2],(1,len(preds)))
    return [np.stack([m.error(t,x,y,d,lo,hi).reshape(-1,4).mean(axis=1)
                      for d in OFFSETS],axis=1) for lo,hi in WINDOWS]


def summary(data,out):
    selected=m.lock(OFFSETS,{k:data[k][0] for k in q.TRAIN},q.TRAIN)
    rows=[];scores=[]
    for i,delay in enumerate(DELAYS):
        for name,keys in [('dev',q.TRAIN),('review',q.REVIEW)]:
            for j,(lo,hi) in enumerate(WINDOWS):
                values=np.mean([data[k][j][i] for k in keys],axis=0)
                locked=values[list(OFFSETS).index(selected[i])]
                if name=='dev' and j==0:
                    scores.append(locked)
                for z,y in zip(OFFSETS,values):
                    rows.append(dict(group=name,left_ms=lo,right_ms=hi,command_ms=delay,
                            report_ms=z,wheels=y,locked_report_ms=selected[i],locked_rmse=locked))
    e.table(out/'指令敏感性.csv',rows)
    choice=int(np.argmin(scores))
    return dict(delays_ms=DELAYS,selected_ms=selected,diagnostic_delay_ms=DELAYS[choice],
                diagnostic_report_ms=selected[choice])
