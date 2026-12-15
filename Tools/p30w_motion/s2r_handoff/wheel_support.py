"""Post-analysis. Reconcile full-episode differences with the fixed 200 ms window population."""
import sys
from pathlib import Path
import numpy as np
from .wheel_run import TRAIN,TEST,s,MS,read,csv_out,require,load
from .wheel import valid,OFFSETS
from s2r_settle.pair import integ

def analyse(inputs,out):
    rows=[]
    frozen=load(out/'冻结.json')
    for n in TRAIN+TEST:
        raw,b=s.state.source(inputs,n)
        board=b['board']
        stamps=raw['state_board_ns']
        lo,hi=stamps.searchsorted(board[[0,-1]])
        ts=stamps[lo:hi]
        t=(ts-board[0])*1.e-9
        state=raw['state'][lo:hi,3::4]
        q=state[:,:,0]
        v=state[:,:,1]
        m=10
        dt=(t[m:]-t[:-m])[:,None]
        valid_rows=valid(q,m)
        valid_rows&=((t[:-m]-t[0]>=.005)&(t[-1]-t[m:]>=.005))[:,None]
        core=np.zeros(len(t)-m,bool)
        moving=core.copy()
        for edge in b['edges']:
            indices=list(s.windows(board,*edge))
            core|=(ts[:-m]>=board[indices[0]])&(ts[m:]<board[indices[-1]+10])
            moving|=(ts[:-m]>=edge[0])&(ts[m:]<edge[1])
        goal=(q[m:]-q[:-m])/dt
        loss=[]
        for lag in OFFSETS:
            pos=integ(t,v,np.clip(t+.001*lag,t[0],t[-1]))
            loss.append((pos[m:]-pos[:-m])/dt-goal)
        loss=np.stack(loss)
        for j,axis in enumerate(raw['joint_names'][3::4]):
            z=valid_rows[:,j]
            e=np.sqrt(np.mean(loss[:,z,j]**2,axis=1)) if z.any() else None
            first=int(ts[:-m][z].min()) if z.any()else None
            last=int(ts[m:][z].max()) if z.any()else None
            rows.append(dict(source=n,axis=axis,support=z.sum(),in_core=sum(core&z),
                active_outside=sum(moving&~core&z),idle_or_transition=sum(z&~moving),
                first_ns=first,last_ns=last,begin_turn_ns=b['edges'][0,0],end_turn_ns=b['edges'][-1,1],
                raw=e[24] if z.any()else None,frozen=e[24+4*frozen['lag']] if z.any()else None,
                diagnostic_ms=OFFSETS[e.argmin()] if z.sum()>=100 else None))
    csv_out(out/'扩展时段.csv',rows)
if __name__=='__main__':
    *args,out=map(Path,sys.argv[1:])
    analyse(tuple(args),out)
