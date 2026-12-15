from s2r_headstart.source import inputs,release

from .core import PARENT,read,require,HERE,sha
from s2r_headstart.source import PRIOR
from unittest.mock import patch
END=900000000000
def stream():
    from s2r_rate import clock
    rows,events=inputs()
    with patch.object(clock,'END',END):
        frames=clock.observations.__wrapped__(2,None)
    b=clock.inputs()[0]
    dual=read(PRIOR.parent/'link/正式/D双摄.csv')
    zero=frames[0][5]
    due=[int(r['due_ns']) for r in rows[:8]]
    sides=events[:8]
    for i,(seq,f,r,q,m,rx,_,d,k) in enumerate(frames):
        require(d==7+i%5294 and seq==7+i and k==7+2*i%857,'time identity')
        pair=dual[d]
        j=k-7
        qf=f+b[j][2]-b[j][1]
        qr=r+b[j+1][2]-b[j+1][1]
        require(q==max(qf,qr) and rx==q+int(pair['legacy_pair_tx']),'time source')
        arrival=release(rx,[qr,qf],[qr+int(pair['rear_tx']),qf+int(pair['front_tx'])],
             [int(pair[key]) if pair[key] else None for key in ('rear_lb','front_lb')])
        event=tuple(t-zero for t in arrival)
        require(max(sides[-1])<min(event),'cross pair')
        sides.append(event)
        due.append(rx-zero)
    ids=[(i+4465)%5301 for i in range(len(due))]
    require(len(frames)>8074 and sides[:8082]==events and frames[-2][2]<=END<frames[-1][2],'continuation')
    return frames,due,sides,ids

def model_inputs(p):
    rows=read(p)
    a=[int(x['due']) for x in rows]
    b=[(int(x['rear']),int(x['front'])) for x in rows]
    c=[int(x['jpeg']) for x in rows]
    legacy,events=inputs()
    require(len(a)>8082 and b[:8082]==events and all(n==(4465+i)%5301 for i,n in enumerate(c)),'source')
    return a,b,c

if __name__=='__main__':
    import sys
    from pathlib import Path
    from .core import save
    frames,dues,clocks,ids=stream()
    p=Path(sys.argv[1])
    save(p,[dict(due=a,rear=b[0],front=b[1],jpeg=c) for a,b,c in zip(dues,clocks,ids,strict=True)])
    require(model_inputs(p)==(dues,clocks,ids),'export')
