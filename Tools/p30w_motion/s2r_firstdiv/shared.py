"""One common causal read horizon for IMU, encoders and smoothed SE2 inputs."""
from .infer import *
def clock(x,lag,kind):
    require(kind in ('publication','nominal') and 0<=lag<=4000,'time convention')
    at=(x.st if kind=='nominal' else x.pub)[x.fire]-lag*1000
    require(np.all(at<x.pub[x.fire]) and np.all(at>x.past_ns),'availability')
    return at

def run(dest):
    dest.mkdir()
    x=prepare()
    summary=[];frames=[];cross=[]
    for kind in ['nominal','publication']:
        for lag in [1450,1350,1400,1500,1600,1700,1800]:
            at=clock(x,lag,kind)
            obs,j,i=observed(x,0,0,at)
            y=modified(x,31,obs)
            err=prior.active(y[x.fire]-x.real[x.fire])
            exact=(abs(err[:,:12]).max(1)<=1.e-6)&(abs(err[:,12:]).max(1)<=1.e-5)
            info=dict(clock=kind,lag_us=lag)
            for r in scores(x,y,**info):summary.append(r)
            for name,a in [('early',(x.pub-x.st)[x.fire]>-MS),('late',(x.pub-x.st)[x.fire]<=-MS)]:
                cross.append(dict(**info,stage=name,count=a.sum(),hits=exact[a].sum(),hip=rms(err[a,:4]),wheel=rms(err[a,12:])))
            if lag==1450:
                for n,k in enumerate(np.flatnonzero(x.fire)):
                    frames.append(dict(**info,n=n,k=k,pub=x.pub[k],sim=x.st[k],offset_us=(x.pub[k]-x.st[k])/1000,
                        at=at[n],joint=x.jt[j[n]],imu=x.it[i[n]],prior=x.past_ns[n],exact=int(exact[n]),
                        leg_peak=abs(err[n,:12]).max(),wheel_peak=abs(err[n,12:]).max(),mode=int(x.mode[k]),
                        ankle_ff=abs((y[k]-x.real[k])[12:,2]).max()))
            print(kind,lag,[(r['stage'],r['hits'],r['count']) for r in cross[-2:]],'hip/wheel',rms(err[:,:4]),rms(err[:,12:]),flush=True)
    dump(dest/'时标.csv',summary);dump(dest/'换钟.csv',cross);dump(dest/'逐拍.csv',frames)
if __name__=='__main__':run(Path(sys.argv[1]))
