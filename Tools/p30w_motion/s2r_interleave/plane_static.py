"""One representative joint vector per verified 200 ms stationary window."""
from pathlib import Path
import numpy as np
import mujoco as mj
from s2r_rate.load_run import (source,base,AXES,predict,sha,require,PROBES,MS,real,window,
                               coverage,counter,verify_model,held,LAG)
from s2r_rate.load_static import quiet
from s2r_passage.ground_raw import D,PINS,INPUT,FILES,source as archive
from s2r_coast.load_math import drive,equilibrium
from s2r_coast.load_contact import points,jac
from s2r_rgb.contact_static import plane as oldplane,steady,fit_rot,up,unit,angle
from s2r_pivot.grip_math import imugrid
from s2r import yaw
from .plane import RADIUS,DIAG,solve,surface,regress,split,heading

RATE=real.ROOT/'unit_tests/task_p30w_s2r_rate/load'
HERE=RATE.parents[1]/'task_p30w_s2r_interleave/plane'
ORIGINS={'开发':'ea33bed59db1aff303f59ecf08def8266d42b91ee2c40301e3be553deb23de54',
         '复验':'bb50abb7490784b2faa6e974ec4409c8ad63dde8912e09715d0a1c97ed9e27d3'}
ORDER=('FL','FR','RL','RR')

def geometry(w,q):
    m=w.model
    d=mj.MjData(m)
    d.qpos[:7]=[0.,0.,1.,1.,0.,0.,0.]
    d.qpos[w.qi]=q
    mj.mj_fwdPosition(m,d)
    ids=[m.geom(x+'_foot_0').id for x in ORDER]
    return d.geom_xpos[ids],d.geom_xmat[ids][:,[2,5,8]]

def forces(w,q,xyzw,torques):
    m=w.model
    d=mj.MjData(m)
    d.qpos[:3]=[0.,0.,1.]
    d.qpos[3:7]=xyzw[[3,0,1,2]]
    d.qpos[w.qi]=q
    mj.mj_forward(m,d)
    ids=np.array([m.geom(x+'_foot_0').id for x in ORDER])
    centre,edge=points(m,d,ids)
    out={}
    for i,pt in enumerate((edge,centre)):
        J=jac(m,d,ids,pt).reshape(12,-1).T
        for method,tau in torques.items():
            rhs=d.qfrc_bias-d.qfrc_passive
            rhs[w.vi]-=tau
            f=equilibrium(J,rhs).reshape(4,3)
            require(min(f[:,2])>0 and (np.linalg.norm(f[:,:2],axis=1)<=.7*f[:,2]).all(),'unsupported proxy')
            out[method+str(i)]=f[:,2]
    return out

def diagnose(w,session,pose,stamp,q,quat,force,group,command):
    c,a=geometry(w,q)
    world=unit(up(quat).mean(0))
    old_n,span=oldplane(c,a)
    floor=surface(c,a,world)
    rows=[]
    eps=.00001
    for side in (1.,.5,0.):
        n,h,v=solve(c,a,side)
        require(np.array_equal(np.sign(v),DIAG),'wheel order')
        _,rx,ry=fit_rot(world,n)
        k=np.sqrt(1-(a@n)**2)
        def calf(delta):
            x=q.copy()
            x[8:12]+=delta*DIAG
            return surface(*geometry(w,x),n,side)
        derivative=(calf(eps)-calf(-eps))/(2*eps)
        loaded={key:float(v@(f*k)) for key,f in force.items()}
        row=dict(site=session,pose=pose,origin=group,start_ns=stamp,side=side,
            yaw=np.degrees(yaw(quat).mean()),old_span=1000*span,
            flat=np.ptp(floor)*1000,raw_span=1000*np.ptp(surface(c,a,world,side)),
            plane=1000*np.ptp(h),tilt_deg=angle(world,n),rx=rx,ry=ry,
            diag_mm=1000*v@h,radius=v@(DIAG*k),calf=v@derivative,
            source_sha=command,**loaded)
        rows.append((row,q))
    return rows

def streams():
    old=[]
    for zone,pin in ORIGINS.items():
        f=D/'原厂策略闭环/坡度辨识01'/zone/'静止窗.csv'
        require(sha(f)==pin,'historical windows')
        old.extend(real.load_rows(f))
    require(len(old)==98,'window count')
    for label in ('CL2','CL3','CR1','CR2','C184','D'):
        if label=='C184':
            r,c=source(label)
            effort,status,errors=(r['state'][:,:,i] for i in (2,5,6))
        else:
            r=archive(label)
            f=D/'备份/全场母源.npz' if label=='D' else INPUT/(FILES[label]+'.npz')
            require(sha(f)==PINS[f],'archive')
            with np.load(f) as d:
                effort,status,errors=(d[k] for k in ('tau','state_num','err_num'))
                np.testing.assert_array_equal(d['send_ns'],r['send_ns'])
                np.testing.assert_array_equal(d['joint_names'],r['joint_names'])
        spans=[(v['pose'],int(v['start']),float(v['plane_mm'])) for v in old if v['name'].startswith(label)]
        if label=='C184':spans.extend(('C184',int(c['t'][0])-i*200*MS,None) for i in range(14,4,-1))
        if label=='D':
            t0=source('D7')[1]['t'][0]
            spans.extend(('D_after',int(t0)+(50000+i*200)*MS,None) for i in range(10))
        yield label,r,effort,status,errors,spans

def windows(w):
    rows=[]
    for label,r,tau,status,err,spans in streams():
        p=base.order(r['joint_names'],AXES)
        jt,it,mt,ct=[r[k] for k in ('send_ns','raw_imu_send_ns','raw_target_send_ns','cmd_t')]
        for pose,t,prior in spans:
            e=t+200*MS
            j=coverage(jt,t,e,4*MS)
            i=coverage(it,t,e,10*MS)
            cmd=coverage(ct,t,e,100*MS)
            k=coverage(mt,t-max(LAG),e,4*MS)
            k=slice(k.start-1,k.stop)
            tape=r['raw_target'][k][:,p]
            q,v,imu,u=r['q'][j][:,p],r['dq'][j][:,p],r['raw_imu'][i],r['cmd'][cmd]
            require(steady(v,imu[:,3:6],u,imu[:,:3]) and counter(tape) and
                (status[j]==4096).all() and not err[j].any(),('invalid',label,t))
            effort=tau[j][:,p]
            torques=drive(held(mt[k],tape[:,:,:6],jt[j],LAG),q,v,w.limit)
            digest=real.fingerprint(jt[j],it[i],mt[k],ct[cmd],u,tape,q,v,imu,effort)
            z=np.median(q,axis=0)
            force=forces(w,z,unit(imu[len(imu)//2,6:10]),{'effort':np.median(effort,axis=0),'PD':np.median(torques,axis=0)})
            part=diagnose(w,label[0],pose,t,z,imu[:,6:10],force,'old' if prior is not None else 'extra',digest)
            if prior is not None:require(abs(part[0][0]['old_span']-prior)<1e-7,'geometry mismatch')
            rows.extend(part)
    require(len(rows)==354,'static coverage')
    return rows

def witness(w):
    rows=[]
    for key in PROBES:
        data=window(key)
        q,quat,tau,info=quiet(key,data,w)
        t=info['start_ns']
        entries=[]
        for u,z in zip(q,quat,strict=True):
            c,a=geometry(w,u)
            world=up(z)
            n,h,v=solve(c,a)
            entries.append([np.ptp(surface(c,a,world))*1000,np.ptp(h)*1000,
                v@h*1000,angle(n,world),np.ptp(solve(c,a,0.)[1])*1000])
        row=dict(clip=key,**info)
        row.update(dict(zip(('flat','plane','diagonal','normal_deg','centre'),np.median(entries,axis=0))))
        prior=next(q for q in real.load_rows(RATE/'正式/静力.csv') if q['clip']==key)
        require(abs(row['flat']-float(prior['spread_med']))<1e-9 and row['source_sha']==prior['source_sha'],'static comparator')
        rows.append(row)
    return rows

def inspect():
    r,a,_,*_=window('C184')
    _,state,_=predict('C184',r,a,{0})
    w=state['world']
    verify_model(w.model,AXES)
    return w,windows(w),witness(w)

def by_pose(rows,side):
    out={}
    for row,q in rows:
        if row['side']==side:
            out.setdefault(row['pose'],[]).append(row)
    cols=('yaw','rx','ry','diag_mm','radius','calf','effort0','PD0','effort1','PD1','plane','raw_span')
    return [dict(pose=k,session=k[0],side=side,n=len(v),**{col:float(np.mean([r[col] for r in v])) for col in cols})
            for k,v in sorted(out.items())]

def fit(train):
    require(len({x['session'] for x in train})==1,'mixed training')
    def vector(label):return np.array([q[label] for q in train])
    y,r,c=map(vector,('diag_mm','radius','calf'))
    ra=float(y@r/(r@r))
    ca=float(y@c/(c@c))
    require(abs(ra)<4 and abs(ca)<20,'out of diagnostic bounds')
    params=split(vector('yaw'),np.stack([vector('rx'),vector('ry')],axis=1))
    X=np.column_stack([r/np.linalg.norm(r),c/np.linalg.norm(c)])
    lock=dict(train=train[0]['session'],count=len(train),side=train[0]['side'],radius_mm=ra,calf_mrad=ca,
        condition=np.linalg.cond(X),static_diff=real.rms(r*ra-c*ca),body_rx=params[0],body_ry=params[1],
        world_rx=params[2],world_ry=params[3])
    for field in ('effort0','effort1','PD0','PD1'):
        f=vector(field)
        adj,k=regress(y,r,f)
        free=np.linalg.lstsq(np.c_[r,-f],y,rcond=None)[0][1]
        lock[field+'_mm']=adj
        lock[field+'_k']=k
        lock[field+'_free']=free
    return lock

def cross(w,rows):
    locks=[]
    compared=[]
    for side in (1.,.5,0.):
        points=by_pose(rows,side)
        require(len(points)==12,'poses')
        for origin,test,anchor in [('C','D','D1_0'),('D','C','CL2_0')]:
            par=fit([r for r in points if r['session']==origin])
            locks.append(par)
            body=np.array([par['body_rx'],par['body_ry']])
            def obs(q):return np.array([q['rx'],q['ry']])
            start,=[r for r in points if r['pose']==anchor]
            local=heading(start['yaw']).T@(obs(start)-body)
            only=heading(start['yaw']).T@obs(start)
            for val in points:
                if val['session']!=test:continue
                target=obs(val)
                z=heading(val['yaw'])
                exact=[]
                for meta,q in rows:
                    if meta['pose']!=val['pose'] or meta['side']!=side:continue
                    _,h,v=solve(*geometry(w,q),side,RADIUS+par['radius_mm']*.001*DIAG)
                    qa=q.copy()
                    qa[8:12]-=par['calf_mrad']*.001*DIAG
                    _,g,u=solve(*geometry(w,qa),side)
                    exact.append([v@h*1000,u@g*1000,np.ptp(h)*1000,np.ptp(g)*1000])
                ra,ca,rspan,cspan=np.mean(exact,axis=0)
                diffs={k:np.linalg.norm(target-pred) for k,pred in [
                    ('raw_deg',0.),('body_deg',body),('floor_deg',z@only),('both_deg',body+z@local)]}
                point=dict(**val,train=origin,anchor=anchor,used_as_anchor=val['pose']==anchor,**diffs,
                    radius_error=ra,calf_error=ca,radius_span=rspan,calf_span=cspan,corrected_diff=ca-ra)
                for field in ('effort0','effort1','PD0','PD1'):
                    point[field+'_err']=val['diag_mm']-val['radius']*par[field+'_mm']+val[field]*par[field+'_k']
                compared.append(point)
    return locks,compared

def anchors(locks,compared):
    from .plane import transfer
    out=[]
    for cfg in locks:
        group=[v for v in compared if v['train']==cfg['train'] and v['side']==cfg['side']]
        body=np.array([cfg['body_rx'],cfg['body_ry']])
        for point in group:
            for other in group:
                if other==point:continue
                anchor=np.array([point['rx'],point['ry']])
                target=np.array([other['rx'],other['ry']])
                def err(b):return np.linalg.norm(transfer(b,anchor,point['yaw'],other['yaw'])-target)
                combined=err(body)
                if point['used_as_anchor']:require(abs(combined-other['both_deg'])<1e-10,'anchor replay')
                out.append(dict(train=cfg['train'],test=other['session'],side=cfg['side'],anchor=point['pose'],
                    predicted=other['pose'],raw_deg=np.linalg.norm(target),body_deg=np.linalg.norm(body-target),
                    floor_deg=err(np.zeros(2)),both_deg=combined))
    require(len(out)==204,'anchor pairs')
    return out
