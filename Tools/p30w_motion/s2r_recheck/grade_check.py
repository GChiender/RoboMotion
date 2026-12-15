"""Independent receipt and terrain verification from full-body and contact archives."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
from s2r_transfer.pose_check import inspect, export
from s2r_rgb.inputs import require,sha,write
from .grade import plane, unseen, CASES, NAMES
from .grade_wait import EXTRA


def contact_values(x,actual,band):
    expected=np.where((x>=2.6)&(x<4.4)&band,.15,1.)
    require(((actual==0)|(actual==expected)).all(),'actual friction differs from scheduled wheel material')


def coverage(actual,force,band):
    normal=(actual==1.)&(force>0)
    low=(actual==.15)&(force>0)
    mixed=int((normal.any(1)&low.any(1)).sum())
    enough=normal.any(0).all() and (not band or low.any(0).all() and mixed>0)
    return bool(enough),mixed


def assess(root,base,entry,s,warm):
    key,sid=entry['case'],entry['id']
    case=key if warm==80 else 'long_'+key
    angle,band=(CASES if warm==80 else EXTRA)[key]
    folder=base/key
    prefix=(folder/sid).relative_to(root).as_posix()
    for name in (sid+'.json',sid+'.npz',sid+'.contact.npz'):
        require(entry['files'][name]==sha(folder/name),'trial hash')
    row,replies=inspect(s,folder,'zero',False)
    raw=json.loads((folder/(sid+'.json')).read_text())
    r=raw['result']
    with np.load(folder/(sid+'.npz')) as src:
        plant=src['plant']
        rates=src['warm_rates']
        pose=src['warm_pose']
        commands=src['command']
        axes=list(src['axis'])
    with np.load(folder/(sid+'.contact.npz')) as src:
        z=dict(src)
    n=len(plant)
    assert list(z['legs'])==NAMES and all(np.isfinite(v).all() for k,v in z.items() if k!='legs')
    assert z['load'].shape==z['mu'].shape==z['zone_x'].shape==(n+warm,4)
    assert z['centers'].shape==(n+warm,4,3)
    assert len(raw['tasks'])==row['actions'] and r['id']==sid
    np.testing.assert_allclose(raw['tasks'][-1][1],s['start'],atol=1.e-12,rtol=0)
    normal,origin=plane(s,angle)
    np.testing.assert_array_equal(z['normal'],normal)
    np.testing.assert_array_equal(z['origin'],origin)
    np.testing.assert_allclose(z['elapsed'],np.arange(1,n+warm+1)*.02,atol=1.e-7,rtol=0)
    if warm>80 and key in CASES:
        with np.load(root/key/(sid+'.npz')) as old:
            np.testing.assert_array_equal(z['initial'][:,:7],old['warm_pose'])
            np.testing.assert_array_equal(z['initial'][:,7:],old['warm_rates'])
    if key=='flat':
        assert set(entry['matched'])=={'plant','command','requested','mit','axis','warm_rates'}
    contact_values(z['zone_x'],z['mu'],band)
    f,m,x=z['load'][warm:],z['mu'][warm:],z['zone_x'][warm:]
    require(f.min()>=-1.e-8 and not np.any((m==0)&(f>0)),'load without contact')
    observed,mixed=coverage(m,f,band)
    tilt=np.degrees(np.arccos(np.clip(1.-2.*(plant[:,4]**2+plant[:,5]**2),-1.,1.)))
    height=(plant[:,:3]-origin)@normal
    stable=bool(height.min()>=.25 and tilt.max()<=45)
    pre=rates[-25:].max(0)
    assert raw['events'][0]['stop']==bool(pre[0]<=.01 and pre[1]<=.05)
    review=next((v for v in raw['events'] if v['status']=='REVIEW'),{})
    tm=review.get('ms')
    reason=r['reason']
    speed=omega=None
    if tm is not None:
        velocity=np.column_stack([np.hypot(*plant[:,7:9].T),abs(plant[:,12])])
        k=80+tm//20
        speed,omega=np.vstack([rates,velocity])[k-25:k].max(0)
        assert review['stop']==bool(speed<=.01 and omega<=.05)
    if reason=='not_stopped':
        assert not review['stop']
        if tm==0:
            assert not commands.any() and not row['accepted']
            row['reason']='cold_start'
        else:
            row['reason']='not_stopped_in_route'
    checks=len(r['images'])==3 and all(v['predicted']==v['expected'] for v in r['images'])
    gates=(row['truth_pass']==1 and checks and observed and stable and not r['contact_issue'])
    if row['truth_pass'] and not gates:
        row['reason']='unstable' if not stable else 'coverage'
    for item in replies:item.update(case=case,layout=sid)
    # Discrete point projection of distance climbed and descended along the plane.
    floor=(plant[:,0]-origin[0])*math.tan(math.radians(angle))
    dif=np.diff(floor)
    failures=[v for v in replies if v['status']!='valid']
    first=failures[0] if failures else {}
    row.update(case=case,name=s['name'],warm_s=warm/50.,slope_deg=angle,band=int(band),
        review_ms=tm,review_action=review['requested']+1 if review else None,
        review_mm_s=speed*1000 if speed is not None else None,review_omega=omega,
        grade_pass=int(gates),steps=n,events=len(raw['events']),start_peak_mm_s=1000*pre[0],
        start_peak_rad_s=pre[1],stop_m=r['stop_m'],home_mm=r['home_error']*1000 if r['complete'] else None,
        first_rejected_ms=first.get('ms'),first_rejected_mm=first.get('true_mm'),
        first_rejected_deg=first.get('true_deg'),complete=int(r['complete']),
        max_tilt_deg=float(tilt.max()),min_normal_height_m=float(height.min()),stable=int(stable),
        height_range_m=float(np.ptp(floor)),climb_m=float(np.maximum(0,dif).sum()),
        descent_m=float(np.maximum(0,-dif).sum()),wheels_loaded=int((f>0).any(0).sum()),
        band_wheels_loaded=int(((m==.15)&(f>0)).any(0).sum()),mixed_samples=mixed,coverage=int(observed),
        both_materials_s=mixed*.02,band_contact_s=float(((m==.15)&(f>0)).any(1).sum()*.02),
        max_x_delay_mm=float(1000*np.abs(x-z['centers'][warm:,:,0]).max()),load_max_N=float(f.max()),
        low_load_wheel_fraction=float(np.mean(f<35)),no_wheel_loaded_samples=int(np.sum((f<=0).all(1))),
        trace=prefix+'.npz',trace_sha256=entry['files'][sid+'.npz'],
        receipts_sha256=entry['files'][sid+'.json'],contact_sha256=entry['files'][sid+'.contact.npz'])
    wheels=[]
    for k,name in enumerate(NAMES):
        low=(m[:,k]==.15)&(f[:,k]>0)
        normal_contact=(m[:,k]==1.)&(f[:,k]>0)
        seq=m[:,k][low|normal_contact]
        wi=axes.index(name+'_foot_joint')
        wheels.append(dict(case=case,layout=sid,wheel=name,samples=n,load_samples=int((f[:,k]>0).sum()),
            normal=int(normal_contact.sum()),band=int(low.sum()),loaded_material_changes=int((np.diff(seq)!=0).sum()),
            load_N_p05=float(np.quantile(f[:,k],.05)),load_N_p50=float(np.median(f[:,k])),
            load_N_p95=float(np.quantile(f[:,k],.95)),load_N_max=float(f[:,k].max()),
            wheel_abs_rad_s_p95=float(np.quantile(abs(plant[:,29+wi]),.95)),
            wheel_abs_rad_s_peak=float(abs(plant[:,29+wi]).max())))
    return row,replies,wheels


def verify(root,extra=True):
    plan=json.loads((root/'plan.json').read_text())
    maps=unseen()
    assert plan['layouts']==maps and plan['cases']=={k:list(v) for k,v in CASES.items()}
    assert plan['code']['grade.py']==sha(Path(__file__).with_name('grade.py'))
    rows,feedback,wheels=[],[],[]
    for warm in ([80,160] if extra else [80]):
        base=root if warm==80 else root/'加长预热'
        logs=json.loads((base/'runs.json').read_text())
        jobs=CASES if warm==80 else EXTRA
        if warm==160:
            p=json.loads((base/'plan.json').read_text())
            assert p['inputs']==sha(root/'plan.json') and p['runs']==sha(root/'runs.json')
            assert p['code']==sha(Path(__file__).with_name('grade_wait.py'))
        assert [(r['case'],r['id']) for r in logs]==[(k,s['id']) for k in jobs for s in maps]
        for r,s in zip(logs,maps*len(jobs),strict=True):
            row,notes,taps=assess(root,base,r,s,warm)
            rows.append(row)
            feedback.extend(notes)
            wheels.extend(taps)
    return rows,feedback,wheels


def groups(rows):
    result={}
    for case in dict.fromkeys(x['case'] for x in rows):
        selected=[r for r in rows if r['case']==case]
        result[case]=dict(n=len(selected),failures={r['layout']:r['reason'] for r in selected if not r['grade_pass']},
             **{k:sum(r[k] for r in selected) for k in ['grade_pass','accepted','actions','receipts','steps','events',
                  'checks','false_accept','rejected','false_reject','mixed_samples','coverage']},
             peak_mm=max((r['max_accepted_mm'] for r in selected if r['valid']),default=None),
             peak_deg=max((r['max_accepted_deg'] for r in selected if r['valid']),default=None),
             peak_dev=max(r['peak_dev_mm'] for r in selected),peak_tilt=max(r['max_tilt_deg'] for r in selected),
             min_height=min(r['min_normal_height_m'] for r in selected),sim_s=sum(r['sim_s'] for r in selected))
    return result


def run(root):
    r,f,w=verify(root)
    dst=root/'核验'
    dst.mkdir()
    export(dst/'逐试次.csv',r)
    export(dst/'逐回执.csv',f)
    export(dst/'轮地接触.csv',w)
    export(dst/'失败案例.csv',[x for x in r if not x['grade_pass']])
    summary=groups(r)
    write(dst/'汇总.json',summary)
    for k,v in summary.items():print(k,v,flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
