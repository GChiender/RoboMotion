"""Counterfactual first 200 ms. Strictly pre-trigger sensory and request prefixes only."""
import sys,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from s2r_frontier import yaw_run as y
from s2r_margin import gravity_score as score
from . import time_replay as q,time_history as hist
from .time_frames import pick,need,residual
b,g,s,e,MS=q.b,y.g,y.s,q.e,q.MS
td=np.arange(401,dtype=np.int64)*500000

def source(r,j):
    at=r['target_board_ns'][j]
    h=b.prefix(r,at)
    y.y.check(h,at)
    grid=r['target_board_ns'][j%5:j:5]
    gaps=np.flatnonzero(abs(np.diff(grid)-10*MS)>=MS)
    if len(gaps):grid=grid[gaps[-1]+1:]
    u=r['cmd_board_ns']
    end=u.searchsorted(at)
    p=residual(grid,u[:end],r['cmd'][:end],at)
    need(p.shape==(10,3) and (np.square(p).sum(1)<=b.prior.CFG['cutoff_value']).all(),'wrong mode')
    return h,at,p,len(grid),u[end-1],int(u[end-1]-at)

def forecast(eng,h,at,order,names,par,profile,guard):
    y.y.check(h,at)
    old=b.before
    def guarded(t,query,bound):
        if guard is not None and query in (at-5*MS+1,at-2*MS+1):
            if isinstance(guard,tuple):
                skip=guard[int(query==at-2*MS+1)]
                i=old(t,at,bound)-skip
                need(i>=0 and 0<at-t[i]<=bound,'insufficient prefix')
                return i
            return old(t,at-guard,bound)
        return old(t,query,bound)
    class Policy(b.Feed):
        tick=0
        def action(self,*args):
            need(not args[0] and not args[-1].any(),'unexpected controller')
            v=super().action(*args[:-1],profile[self.tick])
            self.tick+=1
            return v
    wire=[]
    original=g.wrench
    def record(m,d,idx,up):
        z=original(m,d,idx,up)
        if d.time>.061: return z
        c=d.contact[idx]
        force=np.empty(6)
        b.mj.mj_contactForce(m,d,idx,force)
        joint=m.body_jntadr[m.geom_bodyid[c.geom2]]
        need(joint>=0 and c.dim==3 and np.allclose(c.friction[:2],.7),'wheel')
        v=force[:3]@c.frame.reshape(3,3)
        wheel=list(eng.world.vi[-4:]).index(m.jnt_dofadr[joint])
        wire.append(np.r_[round(d.time/.0005)-1,wheel,c.pos-d.subtree_com[m.body('base_link').id],
                            c.pos-d.xanchor[joint],d.xaxis[joint],v,up])
        return z
    with patch.object(b,'Feed',Policy),patch.object(b,'before',guarded),patch.object(g,'wrench',record):
        z,meta,clip=y.f.forecast(eng,h,at,order,names,400,par,'plane_normal')
    z['wire']=np.array(wire)
    return z,meta,clip

def truth(r,at,order,w,par):
    it=r['imu_board_ns'];jt=r['state_board_ns']
    i=it.searchsorted(at)
    t=it[i-1:i+40]
    im=r['imu'][i-1:i+40]
    j=slice(jt.searchsorted(t[0])-1,jt.searchsorted(at+200*MS)+1)
    stamp=jt[j]
    x=r['state'][j][:,order]
    H=y.gravity_run.observed(w.model,w,g.rotate(par[4:]),g.rotate(par[:2]),t,im,stamp,x[:,:,:2])
    tj=(stamp>at)&(stamp<=at+200*MS)
    ti=(t>at)&(t<=at+200*MS)
    return H,t-at,im[ti,3:6],stamp[tj]-at,np.c_[x[tj,:12,0],x[tj,12:,1]]

def compare(k,label,z,clip,real,names,ref):
    H,tt,imu,tj,meas=real
    ti=tt[(tt>0)&(tt<=200*MS)]
    dense=z['dense']
    pos=g.sample(td,np.c_[dense[:,10:22],dense[:,38:42]],tj)-meas
    gyro=g.sample(td,dense[:,7:10],ti)-imu
    closure=abs((z['H'][1:]-z['H'][0]).sum(1)-z['loads'][:,:,2:].sum((1,2)).cumsum()*.0005).max()
    need(closure<.003,'conservation')
    err=z['commands']-ref
    row=dict(case=k,mode=label,first_full=int(np.all(abs(err[0])<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]))),offset_ns=tt[0],n_imu=len(ti),n_joints=len(tj),
       initial_leg_max=abs(err[0,:12,0]).max(),first_hit=int(abs(err[0,:12,0]).max()<=1.e-6),
       leg_target_rms=s.rms(err[:,:12,0]),clipped=clip,closure=closure,**score.metric(gyro,pos))
    for n,tag in ((4,'20'),(12,'60')):
        dt=tt[n]-tt[0]
        sim=(g.sample(td,z['H'],np.array([dt]))[0]-z['H'][0]).sum()
        measured=(H[n]-H[0]).sum()
        row.update({'dt'+tag:dt,'sim'+tag:sim,'real'+tag:measured,'gap'+tag:abs(sim-measured)})
    axes=[dict(case=k,mode=label,axis=axis,rmse=s.rms(series),peak=abs(series).max())
          for axis,series in zip([*names,'wx','wy','wz'],[*pos.T,*gyro.T],strict=True)]
    return row,axes

def run(o,main,old,sel,out):
    out.mkdir()
    par_file=o/'原厂策略闭环/坡度辨识01/冻结.json'
    need(e.sha(par_file)==y.gravity_run.FIXED,'reference changed')
    full=np.array(json.loads(par_file.read_text())['estimate']['full'])
    dev=json.loads((sel/'辨认.json').read_text())['peak']['train']
    need(dev==[100917,910000],'unexpected dev intersection')
    shared=sum(dev)//2
    plan={'prior':None,'release':None,'guard800':800000,'latest':0,'middle':shared}
    records=[];axes=[];jobs=[]
    eng=s.world();eng.delay[:,0]=y.delays('full')
    for k,r,j,order,path in q.events(main,old):
        direct=k.startswith('D')
        idx=q.KEYS.index(k)-1 if direct else 0
        par=full.copy()
        if k in q.C:par[4:]=par[2:4]
        names=[e.AXES[l]for l in order]
        h,at,p,n,last,age=source(r,j)
        jobs.append(dict(case=k,at=at,history_ticks=min(300,n),last_command_ns=last,
            request_age_ns=-age,train=int(k in q.TRAIN),review=int(k in q.REVIEW),**{f'yaw{i}':v for i,v in enumerate(p[:,2])}))
        clean=hist.cut(r,at)
        chosen=hist.select(clean,at,order)
        jobs[-1].update(chosen)
        safe=b.prefix(clean,at)
        for tag in h:np.testing.assert_array_equal(h[tag],safe[tag])
        pair=(chosen['imu_skip'],chosen['state_skip'])
        result={}
        for label,guard in [*plan.items(),('history',pair)]:
            profile=p*0 if label=='prior' else p
            result[label]=forecast(eng,safe,at,order,names,par,profile,guard)
        # No truth after switch used in simulation. Evaluate once all five rollouts are fixed.
        real=truth(r,at,order,eng.world,par)
        ref=r['target'][q.ids(r,j)][:,order,:6]
        data=dict(axes=names,at=at,par=par,reference=ref,profile=p)
        for i,a in enumerate(real):data['truth%d'%i]=a
        if direct:
            with np.load(o/f'原厂策略闭环/制动力矩01/Y{idx}.npz')as z:
                for name,val in result['prior'][0].items():
                    if name!='wire':np.testing.assert_array_equal(val,z['none_'+name][:len(val)])
            with np.load(o/f'原厂策略闭环/惯性对齐01/E{idx}.npz')as z:
                np.testing.assert_array_equal(real[0],z['measured_H'])
        for label,(z,meta,clip)in result.items():
            for name,val in z.items():data[label+'_'+name]=val
            row,detail=compare(k,label,z,clip,real,names,ref)
            records.append(row);axes.extend(detail)
            print(k,label,*[round(row[f],5)for f in ('initial_leg_max','gap20','gap60','gyro','leg','wheel')],flush=True)
        with (out/(k+'.npz')).open('xb')as f:np.savez_compressed(f,**data)
    for name,rows in [('误差',records),('逐轴',axes),('前史',jobs)]:e.table(out/(name+'.csv'),rows)
    e.write(out/'版本.json',dict(modes={**plan,'history':'12 prior walk updates'},calibration=e.sha(par_file),code={p.name:e.sha(p) for p in [
        *sorted(Path(__file__).parent.glob('time_*.py')),q.PLAN,q.PLAN.with_name('extra.md'),
        *[Path(z.__file__)for z in (y,y.f,y.gravity_run,b,g,s,score)]]}))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
