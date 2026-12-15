from s2r_pivot.free import *
from s2r_rgb.contact_static import Geometry,up,unit,plane,fit_rot
phase.WORK=base.policy_clock.WORK=Path(__file__).parent
for keys in [DEV,CHECK]:
 for k,raw,a,ev in source(keys):
    t=a['t'][0]
    r=phase.independent(a['cmd'],a['t'],base.old.LAG,a['params'])
    g=Geometry(r.world.model)
    js=raw['send_ns'];it=raw['raw_imu_send_ns']
    print(k, a['params'],len(a['t']),np.round((raw['edges']-t)/1e9,2))
    for after in (-1.2,-.6,-.3,0):
        j=(js>=t+int(after*1e9))&(js<t+int((after+.3)*1e9))
        i=(it>=t+int(after*1e9))&(it<t+int((after+.3)*1e9))
        q=raw['q'][j]
        im=raw['raw_imu'][i];rot=up(im[:,6:10])
        n,res=plane(*g(np.median(q,axis=0)))
        R,x,y=fit_rot(unit(rot.mean(0)),n)
        print(after,'peak',round(abs(raw['dq'][j]).max(),2),'gap',round(res*1000,2),'ang',round(x,4),round(y,4),'gyro',im[:,3:6].mean(0).round(5),'acc',im[:,:3].mean(0).round(4))
    if k=='D12':
        for xx in (raw['cmd'],raw['raw_imu'],raw['q']):print(xx.shape)
        for ts in (0,400,600,800,1000,1400,2000,3200,22000):
            j=js.searchsorted(t+ts*MS); i=it.searchsorted(t+ts*MS)
            print(ts,'dq',raw['dq'][j,3::4].round(2),'w',raw['raw_imu'][i,3:6].round(3),'cmd',raw['cmd'][raw['cmd_t'].searchsorted(t+ts*MS)])
