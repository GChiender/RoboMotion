"""Post-hoc vertical impulse validation against held-out IMU increments."""
from itertools import product
from .motion_run import *
from s2r_isolation.state_run import replay
from s2r_sameworld.dynamics_grade import unique

def integral(t,a):
    check(t.shape==a.shape==(5,) and t.dtype==np.int64 and np.isfinite(a).all()
          and np.all(np.diff(t)>0) and max(np.diff(t))<=10*MS,'impulse times')
    return float(.5e-9*np.diff(t)@(a[1:]+a[:-1]))

def support(m,dt,dv,rel):
    check(np.isfinite([m,dt,dv,rel]).all() and dt>0 and m>0,'support conditions')
    return float(m*(9.81+(dv+rel)/dt))

def link(m,d):
    mj.mj_forward(m,d)
    mj.mj_subtreeVel(m,d)
    return float(d.subtree_linvel[1,2]-d.qvel[2])

def measured(w,ids,imu,t,jt,j):
    m=w.model
    mask=jt.searchsorted(t,'right')
    check(mask[0]>0 and mask[-1]<len(jt) and np.diff(jt[mask[0]-1:mask[-1]+1]).max()<=4*MS,'bracket')
    a=np.zeros(5)
    tab=np.zeros((2,5))
    dt=(t[-1]-t[0])*1.e-9
    check(abs(dt-.020)<.0005 and m.opt.gravity[2]==-9.81,'IMU span and gravity')
    for d,i in enumerate(mask):
        alpha=(t[d]-jt[i-1])/(jt[i]-jt[i-1])
        past=j[i-1,:,:2]
        for v,axis in enumerate((past+(j[i,:,:2]-past)*alpha,past)):
            s,_=dr.s.initialize(w,ids,imu[d],axis[:,0],axis[:,1],0)
            tab[v,d]=link(m,s)
            a[d]=s.xmat[1,6:]@imu[d,:3]-9.81
    dv=integral(t,a)
    mass=m.body_subtreemass[1]
    est,last=[support(mass,dt,dv,seq[-1]-seq[0]) for seq in tab]
    return dict(dv=dv,force=est,prev=last,seconds=dt)

def prepost(dest):
    verify()
    expected=lambda *keys:set(product(TRAIN+TEST,map(str,LEADS),ARMS,*keys))
    fields=('key','lead','arm')
    rows=unique(read(dest/'回放.csv'),fields,expected())
    normals=unique(read(dest/'轮地.csv'),fields+('leg',),expected(LEGS))
    w,ids=dr.world()
    m=w.model
    mass=m.body_subtreemass[1]
    locks=json.loads((COAST/'补充来源.json').read_text())
    out=[]
    for key in TRAIN+TEST:
        row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
        rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
        check(not any(x['unequal'] for x in mirror),'mirrors')
        jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
        p=dr.b.base.order(dr.b.NAMES,AXES)
        j=j[:,p];u=u[:,p]
        for lead in LEADS:
            base=(key,str(lead))
            seed=int(rows[base+('base',)]['seed'])
            i=it.searchsorted(seed)
            k=jt.searchsorted(seed,'right')-1
            check(it[i]==seed and jt[k]==int(rows[base+('base',)]['feedback']),'observed start')
            pre,post=[measured(w,ids,imu[y:y+5],it[y:y+5],jt,j) for y in (i-4,i)]
            h=it[i-4:i+5]
            q=slice(jt.searchsorted(h[0],'right')-1,jt.searchsorted(h[-1],'right')+1)
            raw=real.fingerprint(h,imu[i-4:i+5],jt[q],j[q])
            tag=dict(key=key,session=key[0],lead=lead,seed=seed,raw=raw,mass=mass,
              **{'before_'+k:v for k,v in pre.items()},**{'after_'+k:v for k,v in post.items()})
            tape=held(mt,u[:,:,:6],seed+np.arange(40,dtype=np.int64)*STEP,LAG)
            d,_=dr.s.initialize(w,ids,imu[i],j[k,:,0],j[k,:,1],0)
            start=link(m,d)
            for arm in (*ARMS,'persist'):
                if arm=='persist':
                    force=pre['force']
                    dv=pre['dv']*post['seconds']/pre['seconds']
                    closure=None
                else:
                    pair=base+(arm,)
                    s=copy(d)
                    s.qvel[2]=float(rows[pair]['vz'])
                    mj.mj_forward(m,s)
                    s.qacc_warmstart[:]=0.
                    obs=[]
                    def monitor(step,x):
                        obs.append(x.qfrc_constraint[2])
                        if step==39:obs.append(copy(x))
                    replay(w,s,tape,monitor)
                    end=obs.pop()
                    dv=end.qvel[2]-s.qvel[2]
                    force=sum(float(normals[pair+(g,)]['first20']) for g in LEGS)
                    check(abs(force-np.mean(obs))<1.e-7,'solver load match')
                    closure=support(mass,.020,dv,link(m,end)-start)-force
                out.append(dict(**tag,arm=arm,sim_force=force,sim_dv=dv,closure_n=closure,
                    force_err=force-post['force'],last_err=force-post['prev'],dv_err=dv-post['dv']))
    check(len(out)==416 and locks==json.loads((COAST/'补充来源.json').read_text()),'full forecast')
    save(dest/'垂直动量.csv',out)
    write(dest/'追加冻结.json',dict(plan=sha(HERE/'追加.md'),calc=sha(Path(__file__)),
            evidence=[sha(dest/name) for name in ('回放.csv','轮地.csv','垂直动量.csv')]))
    verify()

if __name__=='__main__':prepost(Path(sys.argv[1]))
