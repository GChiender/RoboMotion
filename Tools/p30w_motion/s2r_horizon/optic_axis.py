"""Explain the idealized yaw by joint and retain exact D2 source spans."""
import numpy as np
from .optic_leg import *
from .optic_extract import VIS


def split(q,params,dt):
    """Exact sum under midpoint elementwise product and secant trig differences."""
    mid=lambda a:.5*(a[1:]+a[:-1])
    delta=lambda a:np.diff(a,axis=0)
    x,y,a,l,r,rad=params
    h,u,c,w=np.moveaxis(q.reshape(len(q),4,4),-1,0)
    z=u+c
    d=np.zeros((4,len(dt),4,2))
    d[0,:,:,1]=a*delta(np.cos(h))+mid(l*np.cos(u)+r*np.cos(z)+rad)*delta(np.sin(h))
    d[1,:,:,0]=-l*delta(np.sin(u))
    d[1,:,:,1]=l*delta(np.cos(u))*mid(np.sin(h))
    for i,v in [(1,u),(2,c)]:
        sinc=np.sinc(delta(z)/(2*np.pi))
        d[i,:,:,0]-=delta(v)*(r*np.cos(mid(z))*sinc+rad)
        d[i,:,:,1]-=delta(v)*r*np.sin(mid(z))*sinc*mid(np.sin(h))
    d[3,:,:,0]=-rad*mid(w)*dt[:,None]
    return d


def axes(t,q,params,a,b,hold=False):
    i=int(t.searchsorted(a,'right'))-1
    j=int(t.searchsorted(b))
    require(0<=i<j<len(t),'clock')
    tick=t[i:j+1]
    values=q[i:j+1].copy()
    times=np.concatenate(([a],tick[1:-1],[b]))
    if hold:
        values[-1]=q[j-1]
        values[:,3::4]=0.
    else:
        values[0]=q[i]+(a-t[i])/(t[i+1]-t[i])*(q[i+1]-q[i])
        values[-1]=q[j-1]+(b-t[j-1])/(t[j]-t[j-1])*(q[j]-q[j-1])
    dt=np.diff(times)*1e-9
    p,legs,spin=patch(values,params)
    d=split(values,params,dt)
    require(np.max(abs(d.sum(axis=0)-legs-spin*dt[:,None,None]))<1.e-10,'sum')
    rel=p-p.mean(1,keepdims=True)
    coeff=np.stack([rel[:,:,1],-rel[:,:,0]],axis=-1)/(rel*rel).sum(axis=(1,2))[:,None,None]
    contrib=np.rad2deg((d*coeff[None]).sum(axis=(1,3))).T.ravel()
    if not hold:require(abs(contrib.sum()-solve(t,q,params,a,b)['yaw'])<1e-10,'check')
    return contrib


def main(out):
    verify(out)
    old.references(PRIOR,True)
    params=geometry()
    rows=[];means=[];metadata=dict(urdf=URDF,axis=f.digest(Path(__file__)))
    spans=[]
    for batch in ('D1','D2'):
        data=signals(batch)
        targets={}
        raw=f.RAW/'主操作段_原频率.npz'
        metadata[str(raw.relative_to(f.LAB))]=f.digest(raw)
        with np.load(raw) as z:
            targets['real']=z['target'][:,:,0]
            stamps={k:z[k+'_board_ns'] for k in ['state','target','imu','cmd','gamepad']}
        for name in old.MODELS:
            src=PRIOR.parent.parent/'原厂策略闭环/步态分解01/闭环'/(batch+'_'+name+'.npz')
            metadata[str(src.relative_to(f.LAB))]=f.digest(src)
            with np.load(src) as sim:
                targets[name]=sim['sim_mit'][:,[list(sim['axis_names']).index(k) for k in NAMES],0]
                for k in ('board','tick_ns'):stamps[name+'_'+k]=sim[k]
        for r in read(out/batch/'逐侧.csv'):
            if r['phase']!='tail':continue
            a,b=int(r['t0']),int(r['t1'])
            span={k:r[k] for k in ('event','camera','i','j','t0','t1')}
            span.update(batch=batch)
            for k,t in stamps.items():
                i,j=t.searchsorted([a,b],side='right')-1
                require(0<=i<j<len(t)-1,'coverage')
                span[k+'_left0']=int(i)
                span[k+'_left1']=int(j)
            spans.append(span)
            for name,(t,q,u,w) in data.items():
                for mode,values in [('feedback',axes(t,q,params,a,b)),('target_pose',axes(u,targets[name],params,a,b,True))]:
                    outrow=dict(event=r['event'],camera=r['camera'],source=name,method=mode,total=float(values.sum()))
                    outrow.update(zip(NAMES,values))
                    rows.append(outrow)
    for e in '1234':
        for name in ('real','sr9','selected'):
            for method in ('feedback','target_pose'):
                left,right=[r for r in rows if (r['event'],r['source'],r['method'])==(e,name,method)]
                mean=np.array([.5*(left[x]+right[x]) for x in NAMES]).reshape(4,4)
                q=dict(event=e,source=name,method=method,total=mean.sum())
                q.update(zip(['hip','thigh','calf','wheel'],mean.sum(0)))
                q.update(zip(['FL','RL','FR','RR'],mean.sum(1)))
                means.append(q)
                print(e,name,method,*[round(q[key],3) for key in ['total','hip','thigh','calf','wheel']])
    table(out/'余转输入.csv',spans)
    table(out/'逐轴.csv',rows)
    table(out/'轴组.csv',means)
    dump(out/'输入摘要.json',metadata)


if __name__=='__main__':
    offline()
    main(Path(sys.argv[1]))
