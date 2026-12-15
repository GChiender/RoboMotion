from s2r_response.repeat import *
from s2r_pivot.free import *
from s2r_prefix import past
policy_clock.WORK=Path(__file__).parent
for k,raw,a,e in source(CHECK):
 t=a['t'][0];ts=raw['send_ns'];tt=raw['raw_target_send_ns'];tu=raw['cmd_t'];ti=raw['raw_imu_send_ns']
 ids=np.flatnonzero(np.diff(raw["raw_target"][:,0,0])!=0)+1
 print('times ms',[(x[np.flatnonzero(np.diff(x)>q*MS)]-t)/1e9 for x,q in zip([ts,tt,tu,ti],[4,4,100,10])])
 for offset in range(-24000,100,500):
    start=t+offset*MS
    def sl(x):return slice(*x.searchsorted([start,start+500*MS]))
    motion=raw['raw_target'][sl(tt),3,4]
    if len(motion)<1:continue
    ok=''
    try:
        p=past.reconstruct(raw,dict(names=a['names'],t=np.array([start])))
        ok='yes'
    except Exception as err:ok=str(err)[:13]
    it=tt[ids][sl(tt[ids])]
    stamp=np.round(((it[:2]-start)/MS),1)
    print(offset,round(abs(raw['dq'][sl(ts)]).max(),2),round(abs(raw['raw_imu'][sl(ti),3:6]).max(),2),raw['cmd'][sl(tu)].mean(0).round(2),np.unique(motion),stamp,ok)
