"""Independent archive check using retained 20-ms peaks, old 30-s traces and high-rate edges."""
import csv,sys,math
from pathlib import Path
import numpy as np
from . import stand as s
from .stand import require,load,sha,csv_out


def read(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))


def still(t):
    return len(t)==5001 and np.hypot(*t[:,7:9].T).max()<=.01 and np.linalg.norm(t[:,10:13],axis=1).max()<=.05


def matches(series,value,ms):
    exceed=np.flatnonzero(series>value)
    if ms in (None,''):return not len(exceed)
    return bool(len(exceed) and 20*exceed[0]<float(ms)<=20*(exceed[0]+1))


def wheels(mit,ref,b):
    target=np.tile([0.,0.,0.,0.,5.,60.],(4,1))
    if b!='base':target[:,0]=ref;target[:,3]=8.
    require(np.isfinite(mit).all() and (mit==target).all(),'wheel controls')


def check(row,old,out,prior,initials):
    surf,model,b=[row[k] for k in ('surface','model','mode')]
    path=out/f'{surf}_{model}_{b}.npz'
    require(sha(path)==row['sha'],'trace')
    with np.load(path,allow_pickle=False) as data:
        a={k:data[k] for k in data.files}
    n=len(a['plant']);motion=a['motion'];tail=a['tail'];start=a['start'];state=a['plant']
    require(motion.shape==(n,5) and state.shape==(n,45) and int(row['end_ms'])==20*n,'clock')
    require((a['command']==0).all() and list(a['axis'][-4:])==[k+'_foot_joint' for k in s.ORDER],'axes/command')
    require(all(np.isfinite(x).all() for x in a.values() if x.dtype.kind=='f'),'finite')
    init=a['initial']
    key=('DW' if surf in ('LOW','SLIDE') else 'SIDE' if surf=='SIDE02' else surf,model)
    initial=np.r_[init,a['raw']]
    np.testing.assert_array_equal(initials.setdefault(key,initial),initial)
    np.testing.assert_array_equal(a['ref'],a['raw']+np.array(s.BIAS.get(b,[0.]*4)))
    wheels(a['mit'][:,-4:],a['ref'],b)
    np.testing.assert_array_equal(start[39::40,:13],state[:len(start)//40,:13])
    np.testing.assert_array_equal(tail[::-40,:13],state[::-1][:len(tail[::-40]),:13])
    np.testing.assert_array_equal(abs(start[:,13:]).reshape(-1,40,4).max(1),a['torque'][:len(start)//40])
    lean=np.degrees(np.arccos(np.clip(1-2*(state[:,4]**2+state[:,5]**2),-1,1)))
    observed=np.column_stack([np.hypot(*(state[:,:2]-init[:2]).T)*1000,
       s.yaw_error(state[:,3:7],s.heading(init[3:7])),lean,np.linalg.norm(state[:,7:9],axis=1),
       np.linalg.norm(state[:,10:13],axis=1)])
    require((observed<=motion+1.e-9).all(),'extrema')
    np.testing.assert_allclose(motion.max(0),np.array([float(row[k]) for k in
        ['peak_mm','yaw_deg','tilt_deg','peak_mm_s','peak_xyz']])/[1,1,1,1000,1],rtol=1.e-12)
    for sec in (8,30,60,120):
        saved=row['d'+str(sec)]
        require(abs(float(saved)-observed[sec*50-1,0])<1.e-9 if n>=sec*50 else saved=='','snapshot')
    require(matches(motion[:,0],80,row['first80_ms']) and matches(motion[:,1],5,row['first5deg_ms'])
            and matches(np.max(motion[:,3:]/[.01,.05],axis=1),1,row['first_fast_ms']),'crossings')
    if row['prior']:
        name=surf+'_'+model+'_'+('base' if b=='base' else 'elastic')
        file=old/(name+'.npz')
        require(sha(file)==row['prior']==prior[name],'reference')
        with np.load(file) as rec:
            for key in ('plant','mit'):np.testing.assert_array_equal(rec[key],a[key][:1500])
    loc=(motion[:,:2]<=[80,5]).all()
    settled=n==6000 and loc and still(tail) and motion[:,2].max()<45 and             a['over'].sum()==0 and not row['issue'] and row['reason']=='complete'
    steady=bool(settled and (motion[:,3:]<=[.01,.05]).all())
    require(int(row['tail_hold'])==int(settled) and int(row['continuous'])==int(steady),'verdict')
    require(np.allclose(a['torque'].max(1),np.minimum(60,a['requested'])),'motor saturation')
    m=a['material'];forces=a['contact']
    require(m.shape==(n,4) and forces.shape==(n,4,2) and ((m==0)==(forces[:,:,0]==0)).all(),'contact')
    if surf in s.FRICTION:require((m[m>0]==s.FRICTION[surf]).all(),'contact material')
    detail=[]
    for j,ax in enumerate(s.ORDER):
        detail.append(dict(surface=surf,model=model,mode=b,wheel=ax,
           bias_rad=float(a['ref'][j]-a['raw'][j]),rotation_rad=state[-1,25+j]-init[25+j],
           peak_nm=a['torque'][:,j].max(),rms_frame_peak_nm=np.sqrt((a['torque'][:,j]**2).mean()),
           peak_omega_rad_s=abs(state[:,41+j]).max(),normal_mean_N=forces[:,j,0].mean(),
           normal_peak_N=forces[:,j,0].max(),tangent_peak_N=forces[:,j,1].max(),
           contact_frames=int((m[:,j]>0).sum()),total=n,mu_min=m[:,j][m[:,j]>0].min(),mu_max=m[:,j].max()))
    # Resolve body travel along initial heading and cross heading. The difference also includes leg motion.
    h=s.heading(init[3:7])
    x,y=(state[-1,:2]-init[:2])*1.e3
    forward=float(x*np.cos(h)+y*np.sin(h));lateral=float(-x*np.sin(h)+y*np.cos(h))
    initial_ok=math.hypot(*init[7:9])<=.01 and math.hypot(*init[10:13])<=.05
    extra=dict(surface=surf,model=model,mode=b,full_120=int(n==6000),
        start_mm_s=math.hypot(*init[7:9])*1000,start_gyro=math.hypot(*init[10:13]),start_ok=int(initial_ok),
        all_including_start=int(steady and initial_ok),body_mm=forward,side_mm=lateral,
        wheel_mm=108*np.mean(state[-1,25:29]-init[25:29]),net_mm=observed[-1,0],
        fresh_peak_first1_mm_s=motion[:50,3].max()*1000,fresh_xyz_first1=motion[:50,4].max(),
        trace=row['sha'])
    return detail,extra


def run(old,out):
    s.g.d.offline()
    plan=load(out/'预设.json')
    require(sha(old/'静立.csv')==plan['prior'],'frozen inputs')
    for p,h in plan['sources'].items():require(sha(s.g.ROOT/p)==h,p)
    rows=read(out/'试次.csv')
    require([[r[k] for k in ('surface','model','mode')] for r in rows]==plan['jobs'],'matrix')
    prior={'_'.join(r[k] for k in ('surface','model','mode')):r['sha'] for r in read(old/'静立.csv')}
    wheels_=[];aux=[];initials={}
    for r in rows:
        d,a=check(r,old,out,prior,initials)
        wheels_.extend(d);aux.append(a)
    pairs=[]
    for r in rows:
        if r['mode']=='base':continue
        ref=next(v for v in rows if v['surface']==r['surface'] and v['model']==r['model'] and
                  v['mode']==('base' if r['mode']=='zero' else 'zero'))
        pairs.append(dict(surface=r['surface'],model=r['model'],mode=r['mode'],baseline=ref['mode'],
            end_ms=r['end_ms'],pair_equal_time=int(ref['end_ms']==r['end_ms']),ref_peak_mm=ref['peak_mm'],
            peak_mm=r['peak_mm'],delta_mm=float(r['peak_mm'])-float(ref['peak_mm']),
            delta_yaw_deg=float(r['yaw_deg'])-float(ref['yaw_deg']),
            delta_nm=float(r['peak_nm'])-float(ref['peak_nm']),
            ref_pass=ref['tail_hold'],pass_tail=r['tail_hold'],ref_full=ref['continuous'],pass_full=r['continuous']))
    require(len(wheels_)==184 and len(pairs)==30 and sum(bool(r['prior']) for r in rows)==16,'counts')
    csv_out(out/'四轮.csv',wheels_)
    csv_out(out/'朝向及初态.csv',aux)
    csv_out(out/'差值.csv',pairs)
    print('checked',len(rows),'wheels',len(wheels_),'paired',len(pairs),'old prefixes',16)
    for b in ('base','zero','error'):
        subset=[r for r in rows if r['mode']==b or b=='error' and r['mode'] in s.BIAS]
        print(b,len(subset),[sum(int(r[k]) for r in subset) for k in ('tail_hold','continuous','over60')])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
