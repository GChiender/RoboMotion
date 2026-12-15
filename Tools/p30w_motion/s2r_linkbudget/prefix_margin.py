"""Integer lag bounds. A strict deadline selects the packet before a tie."""
import numpy as np
from .prefix import check,FIT,MS

def interval(stamps,ticks,lag,maximum,value=None):
    check(len(stamps) and len(ticks) and np.all(np.diff(stamps)>0) and
          np.all(np.diff(ticks)>0) and 0<=lag<=maximum,'clock order')
    if value is not None:
        check(len(stamps)==len(value) and value.ndim==2 and np.isfinite(value).all(),'values')
        stamps=stamps[np.r_[True,np.any(np.diff(value,axis=0)!=0,axis=1)]]
    pos=stamps.searchsorted(ticks-lag)
    check(pos.min()>0,'no earlier packet')
    valid=pos<len(stamps)
    lower=max(0,int(np.max(ticks[valid]-stamps[pos[valid]]))) if valid.any() else 0
    upper=min(maximum+1,int(np.min(ticks-stamps[pos-1])))
    check(lower<=lag<upper,'bad interval')
    return lower,upper

def main(dest):
    from s2r_support.plant import source,save,real
    clips=[]
    for k in (*FIT,'D12'):
        r,a=source(k)
        t=r['cmd_t'];cmd=r['cmd']
        tick=int(a['t'][0])+1_500_000+np.arange(-300,2*len(a['t']))*10*MS
        for mode,x in [('index',None),('value',cmd)]:
            lower,upper=interval(t,tick,1_450_000,2*MS,x)
            ix=t.searchsorted(tick-1_450_000)-1
            for b in (lower,upper-1,lower-1,upper):
                if not 0<=b<=2*MS:continue
                i=t.searchsorted(tick-b)-1
                equal=(i.min()>=0 and np.array_equal(ix,i) if mode=='index' else
                       i.min()>=0 and np.array_equal(cmd[ix],cmd[i]))
                check(bool(equal)==(lower<=b<upper),'boundary error')
            clips.append(dict(clip=k,mode=mode,n=len(tick),lower_ns=lower,excluded_ns=upper,
                              allowed_integers=upper-lower))
    save(dest,'可辨识区间',clips)
    print(clips[-2:])
    rows=[r for r in real.load_rows(dest/'标定逐拍.csv') if r['clip']=='CL2']
    flags=[abs(int(r['paired'])-int(r['tick']))>MS//2 for r in rows]
    split=flags.index(True)
    check(all(flags[split:]),'additional jumps')
    counts=[]
    for label,start,end in [('earlier',0,split),('onset',split,split+5),('later',split+5,len(rows))]:
        selected=rows[start:end]
        times=[int(v['paired'])-int(v['tick']) for v in selected]
        counts.append(dict(phase=label,first=start,last=end-1,n=len(selected),min_ns=min(times),
                           max_ns=max(times),missed=sum(v['new_hit']=='0' for v in selected)))
    save(dest,'CL2时差',counts)
if __name__=='__main__':
    from pathlib import Path
    import sys
    main(Path(sys.argv[1]))
