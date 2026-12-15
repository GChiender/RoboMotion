"""A conditional observation error floor for linearly interpolated simulated speed."""
from pathlib import Path
import sys
import numpy as np
from .wheel_math import require

PIN='23b50d7fb9914e0680a97cc3a6b75e9b515997d7ec5bd86e97bab620cc879b34'


def envelope(v,t):
    require(v.ndim==1 and np.isfinite(v).all() and 0<=t<=(len(v)-1)*.5,'velocity')
    age=t-.5*np.arange(max(0,int(2*t)-16),int(2*t)+1)
    age=np.unique(np.r_[0.,.5,1.,8.,age[(age>=0)&(age<=8)]])
    z=np.interp((t-age)*2,np.arange(len(v)),v)
    j=np.searchsorted(age,.5)
    i=np.searchsorted(age,1.)
    mean=np.diff(age[:i+1])@((z[:i]+z[1:i+1])*.5)
    # Two constraints on nonnegative weights: sum=1, mean age=0.5 ms.
    weight=(.5-age[:j,None])/(age[None,j+1:]-age[:j,None])
    pair=(1-weight)*z[:j,None]+weight*z[None,j+1:]
    lo=min(z[j],pair.min());hi=max(z[j],pair.max())
    require(z.min()-1e-12<=lo<=z[j]<=hi<=z.max()+1e-12 and lo-1e-12<=mean<=hi+1e-12,'bounds')
    return z[0],z[j],mean,lo,hi,z.min(),z.max()


def audit(o,out):
    from .wheel_roll import e,text,q,WORK
    path=o/'原厂策略闭环/轮速观测01/选择.json'
    require(e.sha(path)==PIN and text(path)['best']==.5,'encoder prior')
    receipt=text(out/'回执.json')
    require(all(e.sha(out/f)==v for f,v in receipt['files'].items()),'manifest')
    rows=[]
    for k in q.TRAIN+q.REVIEW:
        with np.load(out/(k+'.npz'))as z:record=dict(z)
        time=record['t']/1e6;meas=record['raw'][:,:,1]
        for given in (0,1):
            for slot in (0,receipt['chosen']):
                tag=f'x{given}_{slot}'
                b=record[tag+'_balance']
                np.testing.assert_array_equal(b[1:,4],b[:-1,5])
                v=np.vstack([b[:1,4],b[:,5]])
                a=np.array([[envelope(seq,t) for t in time]for seq in v.T]).transpose(2,1,0)
                raw,lag,avg,lo,hi,lower,upper=a
                np.testing.assert_allclose(raw,record[tag+'_vel'],atol=1e-12)
                signals=(raw,lag,avg,np.clip(meas,lo,hi),np.clip(meas,lower,upper))
                for cutoff in (0,8):
                    sel=time>=cutoff
                    for i,label in enumerate(('FL','FR','RL','RR','all')):
                        span=slice(i,i+1)if i<4 else slice(None)
                        def rms(pred):
                            return np.sqrt(np.mean((pred[sel,span]-meas[sel,span])**2))
                        rows.append(dict(group='dev' if k in q.TRAIN else 'review',case=k,
                            slot=slot,given=given,start_ms=cutoff,wheel=label,n=meas[sel,span].size,
                            **dict(zip(('raw','lag','avg','centroid_floor','free_floor'),map(rms,signals)))))
    require(len(rows)==320,'coverage')
    e.table(out/'观测下界.csv',rows)
    e.write(out/'观测核对.json',dict(prior=PIN,source=e.sha(Path(__file__)),n=len(rows),
                    plan=e.sha(WORK/'observer.md'),receipt=e.sha(out/'回执.json'),file=e.sha(out/'观测下界.csv')))


if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
