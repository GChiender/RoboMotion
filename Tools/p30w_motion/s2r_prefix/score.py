"""Evaluate independent continuous trajectories against historical measurements, by board time."""
from pathlib import Path
import sys
import numpy as np
from s2r_coasting import brake_score as old
from s2r_sweep.clock_review import table
from s2r import yaw
from .run import sha,load,require,base,DEV,CHECK,MS,ARMS,inputs,pins
from . import refresh

WINDOWS={'opening':(0,200),'early':(200,1000),'middle':(1000,3000),'late':(3000,None),'total':(0,None)}
ALL=ARMS+tuple(b+'_10' for b in refresh.ARMS)

def paired(t,query):
    k=t.searchsorted(query)
    require(min(k)>0 and max(k)<len(t),'target gap')
    ix=k-(t[k]-query>=query-t[k-1])
    selected=ix[0]+np.arange(len(query))*5
    require(selected[-1]<len(t) and abs(query[0]-t[ix[0]])<MS and np.all(np.diff(query)==10*MS),'origin')
    return selected,ix

def traces(folder,keys):
    a=folder/'试验'
    b=folder/'刷新'
    require(load(a/'方案.json')['pins']==pins(),'code')
    require(load(a/'开发.json')['plan']==sha(a/'方案.json') and load(a/'复核.json')['dev']==sha(a/'开发.json'),'order')
    cfg=load(b/'方案.json')
    require(cfg['clock']==sha(Path(refresh.__file__)) and cfg['previous']==sha(a/'复核.json') and
            cfg['pins']==pins() and cfg['plan']==sha(refresh.HERE/'前馈计划.md'),'clock source')
    require(load(b/'开发.json')['previous']==sha(b/'方案.json') and load(b/'复核.json')['previous']==sha(b/'开发.json'),'freeze')
    name='开发.json' if keys==DEV else '复核.json'
    reference=load(a/name)['sha']
    updated=load(b/name)['files']
    for key,raw,args,mode in base.read(keys):
        path=a/(key+'_seed.npz')
        require(sha(path)==reference[path.name],'seed hash')
        init=inputs(key,raw,args)
        with np.load(path) as saved:
            require(set(saved)==set(init),'seed fields')
            for k,v in init.items():np.testing.assert_array_equal(saved[k],v)
        for branch in ALL:
            change=branch.endswith('_10')
            f=(b if change else a)/(key+'_'+branch.removesuffix('_10')+'.npz')
            digest=sha(f)
            require(digest==(updated[f.name]['sha'] if change else reference[f.name]),'trajectory hash')
            with np.load(f) as src:z=dict(src)
            if change:
                p=f.with_name(f.stem+'_angles.npz')
                require(sha(p)==updated[f.name]['angles'],'refresh positions')
                with np.load(p) as positions,np.load(a/f.name) as original:
                    check=refresh.verify(z,original,positions['angles'])
                require(all(updated[f.name][k]==v for k,v in check.items()),'feedforward')
            np.testing.assert_array_equal(z['axes'],args['names'])
            np.testing.assert_array_equal(z['t'],args['t'])
            yield key,branch,raw,z,dict(source=f.relative_to(folder).as_posix(),digest=digest,
                tick_ns=int(z['t'][0]),joint_age_ms=(z['t'][0]-init['joint_ns'])/MS,
                imu_age_ms=(z['t'][0]-init['imu_ns'])/MS,mit_age_ms=(z['t'][0]-init['mit_ns'])/MS,
                mode=mode,vx=z['vxy'][0,0],vy=z['vxy'][0,1],gap_max_mm=1000*z['gaps'].max(),
                between_changes=updated[f.name]['changed'] if change else None)

def aligned(raw,z):
    t=z['t']
    states=z['x']
    order=[list(raw['joint_names']).index(k) for k in z['axes']]
    jt,it,mt=(raw[k] for k in ('send_ns','raw_imu_send_ns','raw_target_send_ns'))
    j=jt.searchsorted(t,'right')-1
    i=it.searchsorted(t,'right')-1
    require(min(j[0],i[0])>=0 and max(t-jt[j])<=4*MS and max(t-it[i])<=10*MS,'age')
    imu=raw['raw_imu'][i]
    real=raw['pose'][j][:,order]
    sim=np.c_[states[:,10:22],states[:,38:42]]
    quat=states[:,[4,5,6,3]]
    angle=yaw(quat)-yaw(imu[:,6:10])
    tgt=z['tick']
    from s2r_sweep.clock_math import jumps
    k,near=paired(mt,tgt)
    require(jumps(raw['raw_target'][k[0]:k[-1]+1])==0,'MIT counter gap')
    require(max(abs(mt[k]-tgt))<2*MS,'MIT drift')
    mit=raw['raw_target'][k][:,order,:6]
    return dict(t=t,actual=real,sim=sim,gyro=states[:,7:10]-imu[:,3:6],yaw=np.degrees(angle-angle[0]),
                tilt=old.inclination(imu[:,6:10],quat),ticks=tgt,k=k,near=near,mit=z['mit']-mit,offset=(mt[k]-tgt)/MS)

def by_time(z,v,meta):
    t=v['t']
    delta=v['sim']-v['actual']
    tt=(t-t[0])//MS
    tt2=(v['ticks']-t[0])/MS
    require(np.all(np.diff(t)==20*MS),'clock')
    rows=[];axes=[]
    for name,(a,b) in WINDOWS.items():
        end=b or int(tt[-1])
        mask=(tt>a)&(tt<=end)
        policy=(tt2>a)&(tt2<=end)
        require(mask.sum()==int((end-a)//20) and mask.sum()>0 and not mask[0],'score window')
        ix=np.flatnonzero(mask)
        g=v['gyro'][mask]
        err=delta[mask]
        total=v['mit'][policy]
        valid=policy&(abs(v['offset'])<=1)
        m=v['mit'][valid]
        require(len(m)>0,'no valid MIT')
        d=np.sqrt(np.mean(err**2,axis=0))
        tlt=v['tilt'][mask]
        head=v['yaw'][mask]
        gg=np.sqrt(np.mean(g**2,axis=0))
        groups=dict(**meta,window=name,begin_ms=tt[ix[0]],end_ms=tt[ix[-1]],samples=len(ix))
        rows.append(dict(**groups,leg=old.rms(d[:12]),wheel=old.rms(d[12:]),gyro=old.rms(gg),
              tilt=old.rms(tlt),peak=tlt.max(),yaw=old.rms(head),end_yaw=head[-1],
              leg_worst=d[:12].max(),wheel_worst=d[12:].max(),gyro_worst=max(gg),
              leg_axes_ok=sum(d[:12]<=.02),wheel_axes_ok=sum(d[12:]<=.15),gyro_axes_ok=sum(gg<=.05),
              mit_leg=old.rms(m[:,:12,0]),mit_wheel=old.rms(m[:,12:,1]),mit_hold=old.rms(m[:,12:,2]),
              paired=len(m),excluded=len(total)-len(m),leg_by_count=old.rms(total[:,:12,0]),
              wheel_by_count=old.rms(total[:,12:,1]),max_skew_ms=max(abs(v['offset'][policy])),
              passed=int(d[:12].max()<=.02 and d[12:].max()<=.15 and max(gg)<=.05 and
                         old.rms(tlt)<=1 and tlt.max()<=3)))
        for j,n in enumerate(z['axes']):
            axes.append(dict(**groups,axis=n,unit='rad' if j<12 else 'rad/s',rmse=d[j],bias=err[:,j].mean(),
              peak=np.abs(err[:,j]).max(),mit_rmse=old.rms(m[:,j,int(j>=12)]),passed=int(d[j]<=(.02 if j<12 else .15))))
        for j,n in enumerate('xyz'):
            axes.append(dict(**groups,axis='gyro_'+n,unit='rad/s',rmse=gg[j],bias=g[:,j].mean(),
                   peak=np.abs(g[:,j]).max(),mit_rmse=None,passed=int(gg[j]<=.05)))
    return rows,axes

def collect(folder,out):
    out.mkdir()
    scores=[];axes=[];events=[];routes=[];clock=[]
    for keys in (DEV,CHECK):
        for key,branch,raw,z,link in traces(folder,keys):
            v=aligned(raw,z)
            if branch=='sr9':
                times=raw['raw_target_send_ns']
                for n,(i,k) in enumerate(zip(v['k'],v['near'])):
                    clock.append(dict(series=key,stamp=v['ticks'][n],board=times[i],nearest=times[k],
                        index=i,shift=k-i,offset_ms=v['offset'][n],used=int(abs(v['offset'][n])<=1)))
            meta=dict(series=key,branch=branch)
            routes.append(dict(**meta,**link))
            rows,ax=by_time(z,v,meta)
            scores.extend(rows);axes.extend(ax)
            for j,(name,at) in enumerate(base.labels(raw,key).items()):
                ev,_=old.evaluate(raw,z,name,at,j,meta)
                events+=ev
            print(key,branch,*[round(x['leg'],6) for x in rows],round(rows[-1]['wheel'],4),flush=True)
    require(len(scores)==330 and len(axes)==6270 and len(events)==616,'count')
    for name,rows in [('窗口',scores),('逐轴',axes),('停车',events),('轨迹',routes)]:table(out,name,rows)
    table(out,'配时',clock)
    overview=[]
    for cohort in ('C','D',''):
        for branch in ALL:
            def take(items):return [r for r in items if r['series'].startswith(cohort) and r['branch']==branch]
            stop=[r for r in take(events) if r['phase']=='settle' and r['status']=='ok']
            for window in WINDOWS:
                subset=[r for r in take(scores) if r['window']==window]
                group=dict(cohort=cohort or 'CD',branch=branch,window=window,segments=len(subset),
                     ok=sum(r['passed'] for r in subset),stop_n=len(stop),
                     stop_mean=np.mean([r['abs_yaw'] for r in stop]),stop_max=max(r['abs_yaw'] for r in stop))
                for k in ('leg','wheel','gyro','tilt','yaw','mit_leg','mit_wheel','mit_hold'):
                    group[k]=old.rms([r[k] for r in subset])
                for k in ('leg_worst','wheel_worst','gyro_worst','peak'):group[k]=max(r[k] for r in subset)
                overview.append(group)
    table(out,'分组',overview)

if __name__=='__main__':collect(Path(sys.argv[1]),Path(sys.argv[2]))
