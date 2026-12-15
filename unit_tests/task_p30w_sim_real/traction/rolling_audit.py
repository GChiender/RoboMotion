"""SR12. Offline kinematic consistency on the four SR11 development records."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'policy'))
from turn_cases import (CASES, OUT, SOURCE, MS, compare, dyn, gravity, load_case,
                        plant, read, require, sha)
from experiment import enrich, write


def dot(x,y):
    return np.sum(x*y,axis=-1)


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    require(np.all(norm>1.e-7),'degenerate horizontal geometry')
    return x/norm


def resolve(up,gyro,p,axis,leg,wheel,keep=None):
    """Per-sample common-translation elimination, then separate x and y fits.

    All vectors use body coordinates. Columns of each fit are spin, leg and
    non-yaw attitude motion. Center in a common frame BEFORE projecting on
    individual, possibly nonparallel wheel tangents.
    """
    if keep is None:
        keep=np.arange(4)
    up=unit(up)
    forward=unit(np.array([1.,0.,0.])-up*up[:,:1])
    left=np.cross(up,forward)
    # ZYX heading derivative, not the body z rate when tilted.
    rate=(dot(gyro,up)-up[:,0]*gyro[:,0])/(1.-up[:,0]**2)
    tilt=np.cross((gyro-up*rate[:,None])[:,None],p)
    lever=np.cross(up[:,None],p)
    def center(v):
        return v-v[:,keep].mean(axis=1,keepdims=True)
    arms=center(lever)
    parts=center(np.stack([wheel,leg,tilt],axis=2))
    def fit(direction):
        a=dot(arms[:,keep],direction[:,None])
        b=dot(parts[:,keep],direction[:,None,None])
        denom=dot(a,a)
        require(np.all(denom>1.e-10),'insufficient lever span')
        return -(a[:,:,None]*b).sum(axis=1)/denom[:,None]
    residual=parts.sum(axis=2)+rate[:,None,None]*arms
    tangent=unit(np.cross(axis,up[:,None]))
    return dict(forward=fit(forward),lateral=fit(left),heading_rate=rate,
                tangent_residual=dot(residual,tangent),
                side_residual=dot(residual,np.cross(up[:,None],tangent)),
                height_spread=np.ptp(dot(p,up[:,None]),axis=1))


def geometry(model,q,dq,up,edge=False):
    """Cylinder support material velocities. No contact state is assumed known."""
    mj=dyn.mj
    ids=np.array([model.joint(n).id for n in dyn.JOINTS]).reshape(4,4)
    foot=ids[:,3]
    geoms=[model.geom(n.replace('_joint','_0')).id for n in dyn.JOINTS[3::4]]
    radius,width=model.geom_size[geoms,:2].T
    require(np.all(model.geom_type[geoms]==mj.mjtGeom.mjGEOM_CYLINDER)
            and np.array_equal(model.geom_bodyid[geoms],model.jnt_bodyid[foot])
            and np.all(model.jnt_type[ids]==mj.mjtJoint.mjJNT_HINGE),'unexpected wheel geometry')
    # Verify the centers and cylinder directions are coaxial with the hinges.
    # The center offset is signed and differs for the left and right wheels.
    local_axis=model.jnt_axis[foot]
    delta=model.geom_pos[geoms]-model.jnt_pos[foot]
    c=model.geom_quat[geoms]
    local_z=-gravity(c[:,[1,2,3,0]]*np.array([-1,-1,-1,1]))
    require(np.max(abs(np.cross(local_axis,delta)))<1.e-9
            and np.max(abs(np.cross(local_axis,local_z)))<1.e-9,'non-coaxial cylinder')
    offset=dot(delta,local_axis)
    d=mj.MjData(model)
    d.qpos[:7]=[0.,0.,0.,1.,0.,0.,0.]
    # Axial symmetry permits omitting the saturated wheel angle channels.
    legs=ids[:,:3].reshape(-1)
    qi=model.jnt_qposadr[legs]
    anchors=np.empty((len(q),4,4,3))
    axes=np.empty_like(anchors)
    for i,angles in enumerate(q.reshape(-1,4,4)[:,:,:3]):
        d.qpos[qi]=angles.ravel()
        mj.mj_kinematics(model,d)
        anchors[i]=d.xanchor[ids]
        axes[i]=d.xaxis[ids]
    axis=axes[:,:,3]
    proj=dot(axis,up[:,None])
    rim=unit(-up[:,None]+axis*proj[:,:,None])
    axial=offset-width*np.sign(proj) if edge else offset
    p=anchors[:,:,3]+axis*axial[...,None]+rim*radius[:,None]
    motion=np.cross(axes,p[:,:,None]-anchors)*dq.reshape(-1,4,4,1)
    return p,axis,motion[:,:,:3].sum(axis=2),motion[:,:,3]


def integrate(t,values,start,end):
    require(t[0]<=start<end<=t[-1] and np.all(np.diff(t)>0)
            and np.diff(t).max()<=10*MS and np.isfinite(values).all(),'invalid sampling window')
    interior=(t>start)&(t<end)
    x=np.r_[start,t[interior],end]
    y=np.r_[np.interp(start,t,values),values[interior],np.interp(end,t,values)]
    return float(np.trapz(y,x=(x-start)*1.e-9))


def check_schedule(c,v):
    ticks=c['ticks'][c['warm']:]
    require(np.array_equal(ticks[ticks<=c['end']]-c['anchor'],v['tick_ns'])
            and np.array_equal(np.asarray(dyn.JOINTS)[c['order']],v['command_names'])
            and c['bounds'][3]-c['anchor']==v['zero_ns'],'wrong command timing or order')


def section(t,yaw,fit,start,end,direction,tail=None):
    """Angle closure in degrees, positive in the commanded direction."""
    def degrees(y):
        return float(direction*np.degrees(integrate(t,y,start,end)))
    wheel,leg,tilt=map(degrees,fit['forward'].T)
    heading=degrees(fit['heading_rate'])
    lo,hi=np.interp([start,end],t,yaw)
    offset=0. if tail is None else direction*(tail-hi)
    angle=direction*(hi-lo)
    return dict(yaw=angle+offset,wheel=wheel,leg=leg,tilt=tilt,
                mismatch=heading-wheel-leg-tilt,fusion=angle-heading,tail_offset=offset)


SR11=OUT/'闭环复算'
DEST=SOURCE/'转向接触与制动复验/轮地几何'
WHEELS=[n.split('_')[0] for n in dyn.JOINTS[3::4]]


def recover(c,card,bot):
    """Re-run SR11's saved closed-loop MIT sequence for missing leg rates."""
    name=c['name']
    ix=read(SR11/'index.json')
    file=SR11/(name+'.npz')
    header=SR11/(name+'.json')
    require(sha(file)==ix['files'][file.name] and sha(header)==ix['files'][header.name],
            'SR11 archive drift')
    r=read(header)
    require(name in CASES and r['case']==name and r['trial_status']=='aborted'
            and not (r['physical_transfer'] or r['independent']) and r['verified_scrub']
            and r['input_sha256']==c['meta']['native_sha256']
            and r['npz_sha256']==sha(file) and r['anchor_ns']==c['anchor']
            and r['fingerprint']==dyn.model_fingerprint(bot)
            and c['meta']['urdf_sha256']==card['urdf_sha256'],'unexpected data or plant')
    with np.load(file,allow_pickle=False) as data:
        v=dict(data)
    check_schedule(c,v)
    times=np.r_[c['pre_t'],c['anchor']+v['tick_ns']]
    frames=np.concatenate([c['pre_u'],v['sim_mit'][:,np.argsort(c['order'])]])
    sim=dyn.simulate(bot,c['t0'],c['end'],c['initial'],times,frames,parameters=card['effective_parameters'])
    _,check=compare(c['meta'],c['anchor'],c['real'],sim)
    enrich(check,c['anchor'],c['real'],sim)
    for key,x in check.items():
        if '_geometry_' not in key:
            np.testing.assert_array_equal(v[key],x,err_msg=key)
    # Use the very same sampling operator for both streams. No extrapolation.
    state=v['state_ns']
    imu=v['imu_ns']
    use=(imu>=state[0])&(imu<=state[-1])
    t=imu[use]
    require(0<np.diff(state).min() and np.diff(state).max()<=4*MS
            and 0<np.diff(imu).min() and np.diff(imu).max()<=10*MS,'sensor gap')
    def sample(x,y,at):
        require(x[0]<=at[0] and at[-1]<=x[-1],'sampling outside measurement')
        return np.column_stack([np.interp(at,x,column) for column in y.T])
    series=dict(t_ns=t)
    for tag in ['real','sim']:
        for key in ['q','dq']:
            x=sim['t_ns']-c['anchor']
            values=(sample(x,sim[key],state) if tag=='sim'
                    else c['real'][key][c['real']['tj']>=c['anchor']])
            series[tag+'_'+key]=sample(state,values,t)
        for key in ['gyro','quat','yaw']:
            series[tag+'_'+key]=v[tag+'_'+key][use]
    return r,series


def windows(c):
    start,zero=[c['bounds'][i]-c['anchor'] for i in [0,3]]
    end=c['end']-c['anchor']-250*MS
    return dict(cruise=(start+500*MS,zero-500*MS),brake=(zero,end),
                initial=(zero,zero+200*MS),returning=(zero+200*MS,zero+1500*MS),
                late=(zero+1500*MS,end))


def facts(bot,s,tag,edge=False):
    up=-gravity(s[tag+'_quat'])
    return (up,s[tag+'_gyro'],*geometry(bot.model,s[tag+'_q'],s[tag+'_dq'],up,edge))


def plane_rms(p):
    return np.linalg.svd(p-p.mean(axis=1,keepdims=True),compute_uv=False)[:,-1]/np.sqrt(p.shape[1])


PHASES=dict(cruise='持续转向',brake='回零至末窗',initial='回零后0至200ms',
            returning='回零后200至1500ms',late='回零后1500ms至末窗')
TERMS='yaw wheel leg tilt mismatch fusion tail_offset lateral'.split()
GEOMETRY='height_rms_mm plane_rms_mm tangent_rms_m_s side_rms_m_s'.split()


def evaluate(name,card,bot):
    c=load_case(name)
    r,s=recover(c,card,bot)
    t=s['t_ns']
    direction=int(np.sign(c['aux']['yaw']))
    intervals=windows(c)
    rows={}
    for tag in ['real','sim']:
        baseline=facts(bot,s,tag)
        up,gyro,p,axis,leg,wheel=baseline
        for k,value in zip(('contact','axis','leg_vel','wheel_vel'),baseline[2:]):
            s[tag+'_'+k]=value
        # Differentiate legs only. Wheel encoder positions are clamped.
        velocity=s[tag+'_dq'].copy()
        leg_mask=np.arange(16)%4!=3
        velocity[:,leg_mask]=np.gradient(s[tag+'_q'][:,leg_mask],(t-t[0])*1.e-9,axis=0)
        diffleg=geometry(bot.model,s[tag+'_q'],velocity,up)[2]
        cases={'center':resolve(*baseline),'edge':resolve(*facts(bot,s,tag,True)),
               'q_diff':resolve(up,gyro,p,axis,diffleg,wheel)}
        for i,key in enumerate(WHEELS):
            cases['omit_'+key]=resolve(*baseline,keep=np.delete(np.arange(4),i))
        main=cases['center']
        main['plane_rms']=plane_rms(p)
        for key,x in main.items():
            s[tag+'_'+key]=x
        for kind,fit in cases.items():
            for phase,(a,b) in intervals.items():
                dur=(b-a)*1.e-9
                scale=dur if phase=='cruise' else 1.
                tail=r['braking'][tag]['tail_deg'] if phase in ('brake','late') else None
                row=section(t,s[tag+'_yaw'],fit,a,b,direction,tail)
                row['lateral']=direction*np.degrees(integrate(t,fit['lateral'].sum(axis=1),a,b))
                row={k:float(v/scale) for k,v in row.items()}
                if kind=='center':
                    def rms(x):
                        return np.sqrt(integrate(t,x*x,a,b)/dur)
                    row['height_rms_mm']=1000*rms(main['height_spread'])
                    row['plane_rms_mm']=1000*rms(main['plane_rms'])
                    for src,key in [('tangent_residual','tangent_rms_m_s'),('side_residual','side_rms_m_s')]:
                        row[key+'_by_wheel']=[rms(x) for x in main[src].T]
                        row[key]=np.linalg.norm(row[key+'_by_wheel'])/2
                rows.setdefault(kind,{}).setdefault(phase,{})[tag]=row
    for kind,parts in rows.items():
        for phase,data in parts.items():
            data['sim_minus_real']={k:data['sim'][k]-data['real'][k]
                                    for k in TERMS+(GEOMETRY if kind=='center' else [])}
    record=dict(name=name,status=r['trial_status'],direction=direction,anchor_ns=c['anchor'],
                joint_gap_limit_ns=4*MS,imu_gap_limit_ns=10*MS,n=len(t),
                intervals_ns={k:list(map(int,v)) for k,v in intervals.items()},
                input_sha256=r['input_sha256'],sr11_sha256=r['npz_sha256'],
                sr11_issues=r['issues'],rows=rows)
    validate(record,r)
    return record,s


def validate(record,r):
    direction=record['direction']
    for parts in record['rows'].values():
        for tag in ['real','sim','sim_minus_real']:
            for phase in PHASES:
                row=parts[phase][tag]
                np.testing.assert_allclose(row['yaw'],sum(row[k] for k in TERMS[1:-1]),atol=1.e-10,rtol=0.)
            for k in TERMS:
                np.testing.assert_allclose(parts['brake'][tag][k],
                    sum(parts[p][tag][k] for p in ['initial','returning','late']),atol=1.e-10,rtol=0.)
            if tag!='sim_minus_real':
                for phase,metric in [('cruise','cruise_deg_s'),('brake','tail_minus_zero_deg')]:
                    np.testing.assert_allclose(parts[phase][tag]['yaw'],direction*r['braking'][tag][metric],
                                               atol=1.e-10,rtol=0.)


def tables(records):
    angles='航向 轮转项 腿部项 姿态项 纵向不一致 四元数减陀螺 末窗修正 横向无滑动推算'.split()
    geometry='四轮高差RMS_mm 拟合平面残差RMS_mm 轮向不一致RMS_m_s 横向不一致RMS_m_s'.split()
    summary=[['试次','阶段','对象','角度单位',*angles,*geometry]]
    sensitivity=[['试次','阶段','对象','单项变化','角度单位',*angles]]
    corner=[['试次','阶段','对象','轮位','轮向不一致RMS_m_s','横向不一致RMS_m_s']]
    labels={'real':'实机','sim':'闭环','sim_minus_real':'闭环减实机'}
    for r in records:
        for phase,label in PHASES.items():
            unit='deg/s' if phase=='cruise' else 'deg'
            for tag,text in labels.items():
                data=r['rows']['center'][phase][tag]
                head=[r['name'],label,text]
                summary.append([*head,unit,*[data[k] for k in TERMS+GEOMETRY]])
                for kind,parts in r['rows'].items():
                    sensitivity.append([*head,kind,unit,*[parts[phase][tag][k] for k in TERMS]])
                if tag!='sim_minus_real':
                    for i,wheel in enumerate(WHEELS):
                        corner.append([*head,wheel,data['tangent_rms_m_s_by_wheel'][i],
                                       data['side_rms_m_s_by_wheel'][i]])
    return {'转向分解.csv':summary,'轮位一致性.csv':corner,'接触假设敏感性.csv':sensitivity}


def contract():
    card,bot=plant()
    return dict(sr11_index=sha(SR11/'index.json'),code_sha256=sha(Path(__file__)),
                model=dyn.model_fingerprint(bot),urdf=card['urdf_sha256'],joint_names=dyn.JOINTS,
                wheels=WHEELS,mujoco=dyn.mj.__version__,numpy=np.__version__,
                scope='C_aborted_development',independent=False,physical_transfer=False,
                absolute_slip_measured=False,contact_observed=False)


def generate():
    require(not DEST.exists(),'output exists, use --check')
    before=contract()
    card,bot=plant()
    results=[evaluate(name,card,bot) for name in CASES]
    require(before==contract(),'source changed')
    DEST.mkdir(parents=True,exist_ok=False)
    for record,series in results:
        name=record['name']
        np.savez_compressed(DEST/(name+'.npz'),**series)
        write(DEST/(name+'.json'),record)
        print(name,'SAVED',record['n'])
    for filename,rows in tables([r for r,_ in results]).items():
        with (DEST/filename).open('x',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows(rows)
    write(DEST/'index.json',dict(contract=before,files={p.name:sha(p) for p in DEST.iterdir()}))


def check():
    ix=read(DEST/'index.json')
    require(ix['contract']==contract(),'contract mismatch')
    records=[]
    for name in CASES:
        c=load_case(name)
        r=read(SR11/(name+'.json'))
        record=read(DEST/(name+'.json'))
        require(record['name']==name and record['status']=='aborted'
                and record['input_sha256']==c['meta']['native_sha256']
                and record['sr11_sha256']==sha(SR11/(name+'.npz'))
                and record['anchor_ns']==c['anchor'],'invalid source')
        validate(record,r)
        with np.load(DEST/(name+'.npz'),allow_pickle=False) as s:
            t=s['t_ns']
            require(len(t)==record['n'] and np.all(np.diff(t)>0),'invalid time')
            for tag in ('real','sim'):
                # Independent signed forward fit using all six wheel pairs.
                up=-gravity(s[tag+'_quat'])
                left=unit(np.cross(up,[1.,0.,0.]))
                heading=np.cross(left,up)
                y=dot(s[tag+'_contact'],left[:,None])
                i,j=np.triu_indices(4,1)
                delta=y[:,i]-y[:,j]
                for k,key in enumerate(('wheel_vel','leg_vel')):
                    v=dot(s[tag+'_'+key],heading[:,None])
                    rate=dot(delta,v[:,i]-v[:,j])/dot(delta,delta)
                    np.testing.assert_allclose(rate,s[tag+'_forward'][:,k],atol=1.e-11,rtol=0.)
                    for phase,(a,b) in windows(c).items():
                        x=np.r_[a,t[(t>a)&(t<b)],b]
                        velocities=np.interp(x,t,rate)
                        factor=(b-a)*1.e-9 if phase=='cruise' else 1.
                        value=np.degrees(np.diff(x)@(velocities[:-1]+velocities[1:])*5.e-10)
                        np.testing.assert_allclose(value*record['direction']/factor,
                            record['rows']['center'][phase][tag][TERMS[1+k]],atol=1.e-10,rtol=0.)
        records.append(record)
        print(name,'CHECKED',record['n'])
    expected=tables(records)
    for filename,rows in expected.items():
        with (DEST/filename).open(encoding='utf-8-sig',newline='') as f:
            require(list(csv.reader(f))==[list(map(str,row)) for row in rows],'table mismatch')
    files=list(expected)+[name+ext for name in CASES for ext in ('.npz','.json')]
    require(ix['files']=={file:sha(DEST/file) for file in files},'file checksum mismatch')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    option=parser.add_mutually_exclusive_group(required=True)
    option.add_argument('--generate',action='store_true')
    option.add_argument('--check',action='store_true')
    check() if parser.parse_args().check else generate()
