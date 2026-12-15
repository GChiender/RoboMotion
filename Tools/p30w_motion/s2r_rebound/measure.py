"""Use independent state truth and integrated floor wrench in the pre-brake travel basis."""
from .branch import *
from s2r_obstruction.review import dump
from s2r_mapshift.overrun import projected
def settled(x):
    if not np.isfinite(x).all():raise ValueError('nonfinite')
    if len(x)<25:return None
    ok=(np.linalg.norm(x[:,7:9],axis=1)<=.01)&(abs(x[:,12])<=.05)
    ids=np.flatnonzero(np.convolve(ok.astype(int),np.ones(25,dtype=int),'valid')==25)
    return int(ids[0]+24) if len(ids) else None
def basis(a):
    norm=np.linalg.norm(a)
    if not np.isfinite(norm) or norm<.001:raise ValueError('axis')
    x,y=a/norm
    return np.array([[x,-y],[y,x]])

def one(item):
    job,digests=item
    site=job[0]['site'];mode=job[0]['mode']
    c,s,m,z=parent(job)
    rows=[];values=[];wheels=[];axes=[]
    for arm,k in ARMS.items():
        p=HERE/'对照'/key(job[0])/(arm+'.npz')
        require(sha(p)==digests[arm],'tape')
        with np.load(p,allow_pickle=False) as f:
            x,com,y,force,tau,old,a=[f[n] for n in ('state','com','mit','force','torque','prior','axis')]
            mass=float(f['mass']);check=float(f['residual'])
            require(int(f['zero'])==int(c[z,0]) and check<1e-7,'origin and balance')
        require(np.array_equal(x[0],s[z]) and np.array_equal(old,m[z-1]),'matched')
        if arm=='original':
            require(np.array_equal(x,s[z:z+N+1]) and np.array_equal(y,m[z:z+N]),'unchanged')
        require((y[:,12:,1]==0).all() and (y[:,12:,4]==k[0]).all(),'wheels')
        tag=dict(site=site,mode=mode,arm=arm)
        v=basis(a)
        xy=(x[:,:2]-x[0,:2])@v
        vel=x[:,7:9]@v
        cent=com[:,:2]@v
        speed=np.linalg.norm(vel,axis=1)
        end=settled(x)
        j=int(np.argmax(speed))
        ret,_=projected(x[:,:2],v[:,0])
        legstep=np.abs(y[0,:12,0]-old[:12,0])
        imp=force.reshape(N,40,4,3).sum(axis=1)*.0005
        imp[:,:,:2]=imp[:,:,:2]@v
        total=imp[:4].sum(axis=0)
        # Free base has no external planar force other than ground contact.
        delta=cent[4]-cent[0]
        balance=np.max(abs(delta*mass-total[:,:2].sum(axis=0)))
        history=np.cumsum(imp[:,:,:2].sum(axis=1),axis=0)
        worst=np.max(abs(history-(cent[1:]-cent[0])*mass))
        change=vel[4]-vel[0]
        require(np.isfinite(worst) and np.isfinite(x).all(),'state')
        rows.append(dict(**tag,stopped=int(end is not None),stable_ms=None if end is None else end*20,
           still=int(settled(x[-25:]) is not None),path_mm=1000*np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(),
           far_mm=1000*np.max(np.linalg.norm(xy,axis=1)),reverse_mm=ret*1000,lateral_mm=1000*np.max(abs(xy[:,1])),
           zero_speed=speed[0],peak_speed=speed[j],peak_ms=j*20,extra=speed[j]-speed[0],surge=int(speed[j]-speed[0]>.01),
           peak_along=vel[j,0],peak_lateral=vel[j,1],step_rad=legstep.max(),
           lateral80=vel[4,1],along80=vel[4,0],dv_lateral=change[1],dv_center=delta[1],
           dv_internal=change[1]-delta[1],impulse=total[:,1].sum(),no_load=int(sum(total[:,2]<.001)),
           load_right=total[[1,3],2].sum()/total[:,2].sum(),instant_error=check,momentum80=balance,momentum_max=worst,
           sha256=digests[arm]))
        for j in range(N):
            rec=dict(**tag,ms=j*20,body_forward=vel[j,0],body_left=vel[j,1],center_left=cent[j,1],
               planar=speed[j],along_mm=1000*xy[j,0],left_mm=1000*xy[j,1],yaw_rate=x[j,12])
            for i,n in enumerate(('FL','FR','RL','RR')):
                rec[n+'_dq']=x[j,41+i];rec[n+'_mean_N']=imp[j,i,2]/.02;rec[n+'_left_Ns']=imp[j,i,1]
            values.append(rec)
        for i,n in enumerate(('FL','FR','RL','RR')):
            wheels.append(dict(**tag,wheel=n,along_Ns=total[i,0],left_Ns=total[i,1],vertical_Ns=total[i,2],
                max_N=force[:160,i,2].max(),dq0=x[0,41+i],dq20=x[1,41+i],dq80=x[4,41+i]))
        for i in range(16):
            axes.append(dict(**tag,axis=i+1,unit='rad' if i<12 else 'rad/s',before=old[i,int(i>=12)],
                target=y[0,i,int(i>=12)],initial=x[0,13+i if i<12 else 29+i],value80=x[4,13+i if i<12 else 29+i],
                peak_tau=np.max(abs(tau[:160,i]))))
    return rows,values,wheels,axes

def run(dest,n):
    require(signature()==json.loads((HERE/'试验.json').read_text()),'version')
    digests=json.loads((HERE/'分支摘要.json').read_text())
    items=[(j,digests[key(j[0])]) for j in jobs()]
    with ProcessPoolExecutor(n) as pool:sets=list(pool.map(one,items))
    dest.mkdir()
    for i,name in enumerate(('配对','时序','支撑','逐轴')):
        rows=[r for g in sets for r in g[i]]
        dump(dest/(name+'.csv'),rows)
        if not i:data=rows
    by={a:[r for r in data if r['arm']==a] for a in ARMS}
    summaries=[]
    for arm,rows in by.items():
        agg=dict(arm=arm,n=len(rows),settled=sum(r['stopped'] for r in rows),still=sum(r['still'] for r in rows),
            surge=sum(r['surge'] for r in rows),unloaded=sum(bool(r['no_load']) for r in rows))
        for metric in ['stable_ms','path_mm','far_mm','reverse_mm','lateral_mm','peak_speed','extra','step_rad','momentum_max']:
            arr=[x[metric] for x in rows if x[metric] is not None]
            agg[metric+'_median']=np.median(arr);agg[metric+'_worst']=max(arr)
            agg[metric+'_improve']=sum(x[metric] is not None and b[metric] is not None and x[metric]<b[metric]-1e-9
              for x,b in zip(rows,by['original'],strict=True))
        summaries.append(agg)
        print(arm,agg['n'],agg['settled'],agg['still'],agg['surge'],agg['unloaded'],*[round(agg[k+'_worst'],6) for k in ('stable_ms','path_mm','reverse_mm','peak_speed','momentum_max')])
    dump(dest/'分组.csv',summaries)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
