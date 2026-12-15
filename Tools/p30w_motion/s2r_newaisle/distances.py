"""Raw wall clock and station-bounded travelled-distance comparison of plant poses."""
import csv,sys
from pathlib import Path
import numpy as np
from .design import require,sha,ARMS,IDS
from s2r_impulse.segment import output

def points(xy):
    require(xy.ndim==2 and xy.shape[1]==2 and len(xy)>1 and np.isfinite(xy).all(),'shape')
    p=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    index=np.r_[True,p[1:]>p[:-1]]
    require(p[-1]>0,'standing segment')
    return np.column_stack([np.interp(np.linspace(0,p[-1],101),p[index],q[index]) for q in xy.T])

def deviations(base,other):
    n=min(len(base),len(other))
    require(n>=1 and np.isfinite(base).all() and np.isfinite(other).all(),'samples')
    d=np.linalg.norm(base[:n]-other[:n],axis=1)*1000
    return dict(overlap_ms=20*n,peak_ms=int(d.argmax()+1)*20,
                peak_mm=float(d.max()),same_time_rms_mm=float(np.mean(d*d)**.5))

def arm(root,r,visits):
    f=root/'试验'/r['arm']/'ok'/r['site']/r['source']
    require(sha(f)==r['trace'],'changed trace')
    with np.load(f,allow_pickle=False) as raw:
        pos=raw['plant'][:,:2]
        xy=np.vstack((raw['warm'][-1,:2],pos))
        cmd=raw['command']
    anchors=[int(s['decision_ms'])//20 for s in visits if s['arm']==r['arm'] and s['site']==r['site'] and s['approved']=='1']
    if r['complete']=='1':
        require(len(anchors)==3 and all(i<j for i,j in zip([0,*anchors],[*anchors,len(pos)])),'stops')
        anchors.append(len(pos))
    pieces=[points(xy[i:j+1]) for i,j in zip([0,*anchors],anchors)]
    return pos,cmd,pieces,anchors

def compare(root):
    def read(file):
        with (root/'巡检'/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    allrows=read('执行.csv')
    visits=read('到站.csv')
    for s in IDS:
        rows=[r for r in allrows if r['site']==s]
        require(tuple(x['arm'] for x in rows)==ARMS,'inventory')
        b,u,prior,initial=arm(root,rows[0],visits)
        for r in rows[1:]:
            a,v,new,ends=arm(root,r,visits)
            t=min(len(u),len(v))
            first=np.flatnonzero((u[:t]!=v[:t]).any(axis=1))
            units=min(len(prior),len(new))
            error=np.linalg.norm(np.array(new[:units])-np.array(prior[:units]),axis=-1)*1000 if units else None
            yield dict(site=s,arm=r['arm'],mode=r['mode'],**deviations(b,a),
              delta_end_ms=(len(a)-len(b))*20 if units==4 else None,
              first_change_ms=int(first[0]*20) if first.size else None,paired_legs=units,
              progress_rms_mm=float(np.mean(error**2)**.5) if units else None,
              progress_peak_mm=float(error.max()) if units else None,
              arrival_difference_ms=max(abs(a-b)*20 for a,b in zip(initial[:3],ends[:3])) if units>=3 else None)
if __name__=='__main__':
    root=Path(sys.argv[1])
    output(root/'巡检','配对',list(compare(root)))
