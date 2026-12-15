"""Post-hoc clocks, raw same-time errors and crossed sensor sensitivity."""
from .transfer import *
from math import comb

def slots(t,q):
    # Evaluation only. Match unique board packets within <1 ms of each policy slot.
    k=t.searchsorted(q+M)-1
    if (np.diff(t)<=0).any() or (np.diff(q)<=0).any() or (k<0).any() or (k!=t.searchsorted(q-M,side='right')).any():
        raise ValueError('unmatched slot')
    return k
def split(on,off,stop):
    if off-on<=1500*M or stop<off:raise ValueError('overlap')
    return dict(run=(on,off),start=(on,on+1000*M),mid=(on+1000*M,off-500*M),end=(off-500*M,off),stop=(off,stop+150*M))
def project(x):return x[:,:4]@np.array([1,-1,-1,1])*.25
def instability(x):
    z=x[:,2].min()
    angle=np.degrees(np.arccos(np.clip(1-2*(x[:,4]**2+x[:,5]**2),-1,1))).max()
    return int(z<.35 or angle>35),z,angle
def diagnose(y):
    phi=[sum((y[i]-y[i|b])/(4*comb(3,i.bit_count())) for i in range(16) if not i&b) for b in (1,2,4,8)]
    require(np.isclose(sum(phi),y[0]-y[15]),'partition')
    return phi
def rms(v):return np.sqrt(np.mean(v**2,axis=0))
def scalar(v):return np.sqrt(np.mean(v**2))
def select(t,l,h):
    i,j=t.searchsorted((l,h))
    require(i<j,'empty')
    return slice(i,j)
FREE=('m00','state_age','imu_age','both_age')
def job(row):
    key,arm=row['record'],row['arm']
    f=origin/key/(arm+'.npz')
    require(sha(f)==row['file'],'data')
    with np.load(f,allow_pickle=False) as file:z=dict(file)
    _,r,a,order,rows,_=data[key]
    v=z['history'];grid=a['t'][0]+np.arange(len(v))*STEP
    require(digest(v,z['mit'])==row['signature'] and np.isfinite(v).all(),'state')
    aa=z['audit']
    free=int(arm in FREE)
    require((not len(aa))==bool(free) and (aa[:,:1]>aa[:,1:]).all(),'intervention')
    jt=r['send_ns'];it=r['raw_imu_send_ns'];mt=r['raw_target_send_ns']
    tick=z['tick'][z['fired']]
    k=slots(mt,tick)
    truth=r['raw_target'][k][:,order,:6]
    pred=z['mit'][z['fired']]
    diff=np.column_stack([(pred-truth)[:,:12,0],(pred-truth)[:,12:,1]])
    labels=list(a['names'])+['gx','gy','gz']
    metrics=[];axes=[];series=[]
    for clip,e in rows:
        rec=events[clip]
        windows=split(*map(int,[rec[n] for n in ('on','off','brake')]))
        for phase,(low,high) in windows.items():
            tag=dict(clip=clip,kind=rec['kind'],session=rec['session'],arm=arm,free=free,phase=phase)
            j,i,d,b=[select(x,low,high) for x in [jt,it,tick,grid]]
            x=asof(grid,v,jt[j],STEP)
            err=x[:,10:22]-r['q'][j][:,order[:12]]
            w=x[:,38:]-r['dq'][j][:,order[12:]]
            g=asof(grid,v,it[i],STEP)[:,7:10]-r['raw_imu'][i,3:6]
            md=diff[d]
            danger,h,tilt=instability(v[b])
            vals=np.r_[rms(err),rms(w),rms(g)]
            metrics.append(dict(**tag,start_ns=low,end_ns=high,samples=len(err),gyros=len(g),fires=len(md),
                 match=np.sum((np.abs(md)<=np.r_[[1e-6]*12,[1e-5]*4]).all(axis=1)),slot_us=max(abs(tick[d]-mt[k[d]]))/1000,
                 hip=scalar(err[:,:4]),diagonal=scalar(project(err)),leg=scalar(err),wheel=scalar(w),gyro=scalar(g),
                 worst=vals[:12].max(),joint=labels[np.argmax(vals[:12])],mit_hip=scalar(md[:,:4]),mit_leg=scalar(md[:,:12]),
                 mit_wheel=scalar(md[:,12:]),low_or_tilt=danger,min_z=h,max_tilt=tilt))
            for n,label in enumerate(labels):
                axes.append(dict(**tag,axis=label,unit='rad' if n<12 else 'rad/s',rmse=vals[n],target=rms(md[:,n]) if n<16 else None))
            if phase=='run' and arm in FREE+('m15','teacher') and rec['kind']=='lateral':
                s=jt.searchsorted(tick[d],side='right')-1
                x0=r['q'][s][:,order[:4]]
                x1=asof(grid,v,jt[s],STEP)[:,10:14]
                for ts,real,sim,mreal,msim in zip(jt[s],project(x0),project(x1),project(truth[d,:,0]),project(pred[d,:,0])):
                    series.append(dict(clip=clip,arm=arm,ms=(ts-low)/M,real=real,sim=sim,mit_real=mreal,mit_sim=msim))
    return metrics,axes,series
FIELDS='hip diagonal leg wheel gyro worst mit_hip mit_leg mit_wheel'.split()
def summary(rows):
    for group in ('lateral','other_C','turn_D'):
        clips=[r for r in rows if ('turn_D' if r['session']=='D' else 'lateral' if r['kind']=='lateral' else 'other_C')==group]
        for p in ('run','start','mid','end','stop'):
            for arm in ARMS:
                x=[r for r in clips if r['phase']==p and r['arm']==arm]
                require(len(x)==4,'weight')
                yield dict(cohort=group,phase=p,arm=arm,flagged=sum(r['low_or_tilt'] for r in x),
                    fires=sum(r['fires'] for r in x),match=sum(r['match'] for r in x),
                    **{n:np.mean([r[n] for r in x]) for n in FIELDS})
def factors(groups):
    for g in groups:
        if g['arm']!='m00':continue
        p={r['arm']:r for r in groups if r['phase']==g['phase'] and r['cohort']==g['cohort']}
        for n in FIELDS:
            x=[p[a][n] for a in ARMS[:16]]
            phi=diagnose(x)
            yield dict(cohort=g['cohort'],phase=g['phase'],field=n,base=x[0],all_channels=x[15],
                 hip=phi[0],other=phi[1],wheel=phi[2],imu=phi[3],flags=sum(p[a]['flagged'] for a in ARMS[:16]))
def run(folder,out,n):
    global origin,data,events
    origin=folder
    data=inputs()
    events={r['clip']:r for r in read(OLD.parent/'real/正式/事件.csv')}
    index=read(folder/'摘要.csv')
    require(len(index)==180 and {(r['record'],r['arm']) for r in index}=={(c,a) for c in data for a in ARMS},'incomplete')
    with ProcessPoolExecutor(n,mp_context=multiprocessing.get_context('fork')) as pool:results=list(pool.map(job,index))
    out.mkdir()
    table,axis,trace=([r for group in results for r in group[i]] for i in range(3))
    groups=list(summary(table))
    for filename,rows in [('动作',table),('逐轴',axis),('轨迹',trace),('分组',groups),('因子',list(factors(groups))),('时钟',index)]:
        dump(out/(filename+'.csv'),rows)
    print(len(table),len(axis),len(trace))
if __name__=='__main__':run(HERE/'复演',Path(sys.argv[1]),int(sys.argv[2]))
