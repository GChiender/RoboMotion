"""Rigid contact geometry, no inferred actuator onsets or physical ground truth."""
from pathlib import Path
import csv,json,sys
import numpy as np
from s2r_blind.rear_geo import static,q,p,e,NS,mj
from s2r_blind.rear_roll import ROOT
from s2r_rgb import contact as contact
from .fit_math import require,normal,identify

SOURCE=ROOT/'unit_tests/task_p30w_s2r_blind/rear/正式/几何'
PLAN=ROOT/'unit_tests/task_p30w_s2r_watch/fit/plan.md'
PIN='4e13e8dac8cd557364fccb688ac9a3ac839e06631d5323e090d223fe15403020'
INDEX='9e8b2e31ce4400cbef58246f8c415d8cc2c1e3a716ec359a9115677f51201657'
REVIEW='bb50abb7490784b2faa6e974ec4409c8ad63dde8912e09715d0a1c97ed9e27d3'
LABELS=('FL','FR','RL','RR')
ORDER=[0,2,1,3]
EPS=1e-5

def loadcsv(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))

def frame(geom,angles):
    points,ax=geom(angles)
    n,span=static.plane(points,ax)
    az=ax@n
    k=np.sqrt(1-az**2)
    x=points-contact.RADIUS*(n-ax*az[:,None])/k[:,None]-contact.HALF*np.sign(az)[:,None]*ax
    v=normal(x[:,:2])
    h=x@n
    require(abs(np.ptp(h)-span)<1e-10 and np.array_equal(np.sign(v),[1,-1,-1,1]),'frame')
    def heights(d):
        a=angles.copy()
        a[2::4]+=d
        u,w=geom(a)
        z=w@n
        return u@n-contact.RADIUS*np.sqrt(1-z*z)-contact.HALF*abs(z)
    J=(heights(EPS)-heights(-EPS))/(2*EPS)
    return tuple(a[ORDER]for a in (v,h-h.mean(),k,J))

def static_rows(o,main,old,geom,group):
    directory=o/'原厂策略闭环/坡度辨识01'
    file=directory/('开发'if group=='dev'else '复验')/'静止窗.csv'
    saved=json.loads((SOURCE/'静态.json').read_text())
    require(e.sha(file)==(saved['window'] if group=='dev' else REVIEW),'window list')
    rows=loadcsv(file)
    for label in (('D1','CL2','CR1') if group=='dev' else ('D2','CL3','CR2')):
        raw=q.load(main if label.startswith('D') else old/(q.C[label]+'.npz'),label.startswith('D'))
        t=raw['state_board_ns']
        u=raw['imu_board_ns']
        for win in rows:
            if win['name']!=label:continue
            a,b=int(win['start']),int(win['end'])
            i,j=t.searchsorted([a,b]);ii,jj=u.searchsorted([a,b])
            require(j-i==int(win['joint']) and jj-ii==int(win['imu']) and np.diff(t[i:j]).max()<=4*NS
                    and np.diff(u[ii:jj]).max()<=10*NS,'static timing')
            x=raw['state'][i:j]
            require(np.abs(x[:,:,1]).max()<.05 and (x[:,:,5]==4096).all() and not x[:,:,6].any(),'health')
            z=np.median(x,axis=0);ori=raw['imu'][ii:jj]
            fields=frame(geom,z[:,0])
            require(abs(np.ptp(fields[1])*1000-float(win['plane_mm']))<1e-8,'static span')
            yield dict(group=group,case=win['pose'],phase='steady',ns=a),fields,z,ori[len(ori)//2]

def pose_mean(items,field):
    return np.mean([np.mean([r[1][field] for r in items if r[0]['case']==k],axis=0)
               for k in sorted({r[0]['case']for r in items})],axis=0)

def freeze(o,main,old,dest):
    require(e.sha(SOURCE/'静态.json')==PIN and e.sha(SOURCE/'几何.json')==INDEX,'previous run')
    lock=json.loads((SOURCE/'静态.json').read_text())
    base=o/'原厂策略闭环/坡度辨识01/冻结.json'
    require(e.sha(base)==lock['source']==p.y.gravity_run.FIXED,'angles')
    cfg=json.loads(base.read_text())
    geom=static.Geometry(p.s.world().world.model)
    items=list(static_rows(o,main,old,geom,'dev'))
    require(len(items)==52 and len(set(r[0]['case']for r in items))==6,'support')
    rad=np.asarray(lock['offset_m'])
    prior=pose_mean([(key,[h/k])for key,(_,h,k,_),_,_ in items],0)
    np.testing.assert_allclose(rad,prior,rtol=0,atol=1e-12)
    calf=rad*pose_mean(items,2)/pose_mean(items,3)
    require(np.isfinite(calf).all(),'singular calf')
    evidence=dict(order=LABELS,urdf=cfg['urdf'],source=PIN,dev_windows=52,dev_poses=6,
              projection=pose_mean(items,2).tolist(),jacobian=pose_mean(items,3).tolist(),
              effective_radius_m=rad.tolist(),calf_reference_rad=calf.tolist(),
              plan=e.sha(PLAN),pose={n:cfg['estimate'][n] for n in ('full','acc')},
              code={a.name:e.sha(a)for a in sorted(Path(__file__).parent.glob('fit_*.py'))})
    dest.mkdir()
    e.write(dest/'静态映射.json',evidence)
    print('rad',rad,'calf',calf,flush=True)
    return geom,items,rad,calf,cfg['urdf']

def fit_model(model,change,rad,calf):
    from s2r_blind.rear_geo import apply
    require(change in ('radius','calf','original'),'geometry')
    if change=='original':return
    if change=='radius':
        apply(model,rad)
    else:
        ids=[model.joint(ax+'_calf_joint').qposadr[0]for ax in LABELS]
        require(not model.qpos0[ids].any(),'reference')
        model.qpos0[ids]=calf
        mj.mj_setConst(model,mj.MjData(model))

def a_rows(o,old,geom,urdf):
    from s2r_recheck import doubles
    folder=o/'原厂策略闭环/时钟与执行响应01'
    require(doubles.st.read_case(folder/'跨场原片','A0')[2]==urdf,'URDF')
    data,seams,events=doubles.data(folder,old)
    require(list(data['joint_names'])==contact.NAMES,'axis names')
    require(len(events)==4 and doubles.st.audit(data,events[0][0][1]-40*NS,events[-1][-1][2]-1)['issues'],'A outage')
    spec=json.loads((folder/'跨场原片/sessions.json').read_text())
    require(spec['device']=='P30W-C0-HW0D3','identity')
    sources=[(data,'A','A'+str(i),phases[:3])for i,phases in enumerate(events)]
    for key in ('B6','C79','C184','D27'):
        raw,phases,origin=doubles.st.read_case(folder/'跨场原片',key)
        require(origin==urdf and list(raw['joint_names'])==contact.NAMES,'historical session')
        _,start,end=phases[0]
        sources.append((raw,'cross',key,[(key+'_pre',start-1000*NS,start),(key+'_sit',start,end)]))
    for data,category,k,phases in sources:
        t,u=data['send_ns'],data['raw_imu_send_ns']
        stats=doubles.st.audit(data,phases[0][1]-40*NS,phases[-1][2]-1)
        require(not stats['issues'],'interrupted phase')
        for tag,a,b0 in phases[:3]:
            labels=np.arange(a,b0,20*NS,dtype=np.int64)
            l,h=t.searchsorted([a,b0])
            where=t.searchsorted(labels).clip(l,h-1)
            alt=np.maximum(where-1,l)
            chosen=np.where(abs(t[where]-labels)<abs(t[alt]-labels),where,alt)
            require(np.max(abs(t[chosen]-labels))<=4*NS and np.all(np.diff(chosen)>0),'support clock')
            im=u.searchsorted(t[chosen])
            im-=abs(u[im-1]-t[chosen])<abs(u[im]-t[chosen])
            require(abs(u[im]-t[chosen]).max()<=10*NS,'imu timing')
            for j,n in zip(chosen,im):
                z=np.c_[data['q'][j],data['dq'][j],data['tau'][j]]
                fields=frame(geom,z[:,0])
                item=dict(group=category,case=k,phase=tag.split('_')[1],ns=t[j])
                if item['phase']=='sit':
                    points,ax=geom(z[:,0])
                    direction=static.plane(points,ax)[0]
                    board=data['raw_target_send_ns']
                    for lag in (0,6):
                        cut=t[j]-lag*NS
                        pick=board.searchsorted(cut,'right')-1
                        require(pick>=0 and 0<=cut-board[pick]<=4*NS,'target gap')
                        target=data['raw_target'][pick,:,:6]
                        require((target.reshape(4,4,6)[:,:3,3]>0).all(),'leg position control')
                        centres,axes=geom(target[:,0])
                        h=static.relative(centres@direction,axes@direction)
                        item[f'cmd{lag}_mm']=1000*(fields[0]@h[ORDER])
                yield item,fields,z,data['raw_imu'][n]

def metrics(items,geom,rad,calf):
    qx=np.asarray([r[2][:,:3]for r in items])
    imu=np.array([r[3]for r in items])
    load=contact.geometry(geom.m,dict(q=qx[:,:,0],v=qx[:,:,1],effort=qx[:,:,2],
              omega=imu[:,3:6],attitude=imu[:,[9,6,7,8]],mit=np.zeros((len(qx),16,6))))['balance'][:,ORDER]
    require(np.isfinite(load).all(),'support estimate')
    rows=[]
    for i,(key,(v,h,k,J),x,_) in enumerate(items):
        y=x[:,0].copy()
        y[2::4]-=calf[ORDER]
        points,ax=geom(x[:,0])
        n,_=static.plane(points,ax)
        baseline=points@n-contact.RADIUS*np.sqrt(1-(ax@n)**2)-contact.HALF*abs(ax@n)
        shifted,axis=geom(y)
        low=shifted@n-contact.RADIUS*np.sqrt(1-(axis@n)**2)-contact.HALF*abs(axis@n)
        exact=(baseline-low)[ORDER]
        # The raw static/dynamic contact geometry uses body coordinates.
        # Only a flat support plane is assumed. The IMU enters the force proxy.
        m=geom.m;d=geom.d
        geom(x[:,0])
        gaps=[]
        for g in range(m.ngeom):
            if g in geom.geoms or not m.geom_bodyid[g]:continue
            local=n@d.geom_xmat[g].reshape(3,3)
            size=m.geom_size[g]
            if m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX:
                low0=d.geom_xpos[g]@n-abs(local)@size
            elif m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:
                low0=d.geom_xpos[g]@n-np.linalg.norm(local[:2])*size[0]-abs(local[2])*size[1]
            else:raise ValueError('geometry')
            gaps.append(low0-baseline.max())
        raw=v@h*1000;radius=v@(k*rad)*1000;cal=v@exact*1000
        rows.append(dict(**key,observed_mm=raw,radius_mm=radius,calf_mm=cal,linear_mm=v@(J*calf)*1000,
                         radius_error_mm=raw-radius,calf_error_mm=raw-cal,delta_mm=cal-radius,
                         mean_calf_rad=x[2::4,0].mean(),other_min_mm=1000*min(gaps),
                         force_min_N=min(load[i]),force_mode_N=v@load[i],force_total_N=load[i].sum()))
    return rows

def pooled(rows):
    keys=sorted({r['case']for r in rows})
    return [dict(case=k,**{f:np.mean([a[f] for a in rows if a['case']==k])
             for f in ('observed_mm','radius_mm','calf_mm','linear_mm','force_mode_N')})for k in keys]

def test(rows,name,cutoff,omitted=''):
    a=[r for r in rows if r['case']!=omitted]
    if cutoff:
        keep=[r for r in a if r['force_min_N']>=cutoff and r['other_min_mm']>0]
    else:
        keep=pooled(a)
    if len(keep)<3:return dict(panel=name,cut_N=cutoff,omit=omitted,total=len(a),used=len(keep))
    x=np.array([[r['radius_mm'],r['calf_mm'],r['force_mode_N']]for r in keep])
    y=np.array([r['observed_mm']for r in keep])
    p=identify(x[:,:2],y);b=identify(x,y)
    r,c=p['coef'] or (None,None);r2,c2,f=b['coef'] or (None,None,None)
    rms=lambda v:np.mean(v*v)**.5
    return dict(panel=name,cut_N=cutoff,omit=omitted,total=len(a),used=len(keep),
          observed_rms_mm=rms(y),radius_rms_mm=rms(y-x[:,0]),calf_rms_mm=rms(y-x[:,1]),
          contrast_rms_mm=rms(x[:,1]-x[:,0]),linearization_rms_mm=rms(x[:,1]-np.array([r['linear_mm']for r in keep])),
          rank=p['rank'],condition=p['condition'],angle_deg=p['angle_deg'],radius_coef=r,calf_coef=c,
          fit_rms_mm=p['fit_rms'],condition3=b['condition'],radius_with_load=r2,calf_with_load=c2,
          load_coef_mm_per_N=f,loaded_fit_rms_mm=b['fit_rms'])

def launch(o,main,old,dest):
    geom,items,rad,calf,urdf=freeze(o,main,old,dest)
    items.extend(static_rows(o,main,old,geom,'review'))
    require(len(items)==98,'stationary windows')
    items.extend(a_rows(o,old,geom,urdf))
    rows=metrics(items,geom,rad,calf)
    e.table(dest/'板时轮底.csv',rows)
    scores=[]
    for group in ('dev','review','A'):
        block=[r for r in rows if r['group']==group]
        for cutoff in (contact.SENSITIVITY if group=='A'else (0,)):
            for omit in ['',*sorted({r['case']for r in block})]:
                scores.append(test(block,group,cutoff,omit))
            if group=='A':
                for key in ('rise','hold','sit'):
                    scores.append(test([r for r in block if r['phase']==key],group+'_'+key,cutoff))
    train=[r for r in rows if r['case']=='A0' and r['phase']=='rise']
    model=test(train,'A0_rise',35.)
    scores.append(model)
    transfer=[]
    for group in ('A','cross','dev','review'):
        sessions=sorted({(x['case'],x['phase'])for x in rows if x['group']==group})
        for case,phase in sessions:
            part=[x for x in rows if x['case']==case and x['phase']==phase]
            for cut in (contact.SENSITIVITY if group in ('A','cross')else (0,)):
                keep=[x for x in part if not cut or (x['force_min_N']>=cut and x['other_min_mm']>0)]
                row=dict(group=group,case=case,phase=phase,cut_N=cut,total=len(part),n=len(keep),
                         force_low=sum(x['force_min_N']<cut for x in part),
                         nonwheel=sum(x['other_min_mm']<=0 for x in part))
                if keep:
                    y,r,c,L=np.array([[x[k] for x in keep]for k in ('observed_mm','radius_mm','calf_mm','force_mode_N')])
                    pred=model['radius_coef']*r+model['calf_coef']*c
                    row.update(measured_mm=y.mean(),radius_mm=r.mean(),calf_mm=c.mean(),A0_fit_mm=pred.mean(),
                            radius_rmse_mm=np.mean((y-r)**2)**.5,calf_rmse_mm=np.mean((y-c)**2)**.5,
                            A0_rmse_mm=np.mean((y-pred)**2)**.5,force_mode_N=L.mean())
                    if phase=='sit':
                        for lag in (0,6):
                            cmd=np.array([z[f'cmd{lag}_mm']for z in keep])
                            row[f'cmd{lag}_mm']=cmd.mean()
                            row[f'track{lag}_mm']=(y-cmd).mean()
                            row[f'track{lag}_rms_mm']=np.mean((y-cmd)**2)**.5
                transfer.append(row)
    e.table(dest/'跨动作.csv',transfer)
    e.table(dest/'可辨识性.csv',scores)
    e.write(dest/'支撑.json',dict(samples=len(rows),index=e.sha(dest/'静态映射.json'),data=e.sha(dest/'板时轮底.csv'),
                          cross=e.sha(dest/'跨动作.csv'),extra=e.sha(PLAN.with_name('extra.md')),coeff=e.sha(dest/'可辨识性.csv'),review_window=REVIEW))
    print('support',len(rows),flush=True)

if __name__=='__main__':launch(*map(Path,sys.argv[1:]))
