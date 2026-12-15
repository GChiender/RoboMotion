"""Matched screens, trajectory details and support comparisons."""
from itertools import product
from statistics import mean
from math import isfinite
from s2r_sameworld.dynamics_grade import gate,unique
from s2r_sameworld.dynamics_summary import GROUPS
from .motion_run import (read,write,save,sha,pins,verify,check,Path,HERE,TRAIN,TEST,ABORT,
        ARMS,AXES,LEGS,LEADS,MS,PIN,GROUP,dr,sys,json)
from .motion_settle import BRANCHES
from .motion_observer import LOADS

FIELDS=('key','lead','arm')
KEYS=TRAIN+TEST
SYN=('base','dynamic','static','equal','lowest')
def roster(*x):return set(product(KEYS,map(str,LEADS),*x))
def absolute(current,k):return mean(abs(float(r[k])) for r in current)
def avg(current,k):return mean(float(r[k]) for r in current)
def number(r,k):return float(r[k])

def paired(data,arms=ARMS):
    rows=unique(data,FIELDS,roster(arms))
    for i,r in rows.items():
        ref=rows[i[:2]+('base',)]
        check(r['session']==i[0][0] and (r['status']=='aborted')==(i[0] in ABORT) and
            all(ref[k]==r[k] for k in ('seed','feedback','hold','source','target','status','start_ns',
               'end_ns','measured','history','history_start','previous_mit')),'paired')
        check(int(r['history_start'])<int(r['seed'])<int(r['hold'])<=int(r['start_ns'])<int(r['end_ns'])
             and int(r['feedback'])<=int(r['seed']) and int(r['previous_mit'])<=int(r['seed']),'future')
        check(all(isfinite(float(r[k])) for k in ('vz','measured','sim','err','abs_deg','err180','entry_h',
              'leg','wheel','tilt','peak_tilt','gyro','yaw_rms')) and
             abs(float(r['sim'])-float(r['measured'])-float(r['err']))<1.e-9 and
             abs(abs(float(r['err']))-float(r['abs_deg']))<1.e-9,'metrics')
    return rows

def acceptable(scores,a):
    chosen=[r for r in scores if r['arm']==a]
    return (len(chosen)==len(GROUPS)*len(LEADS) and
        {(s['group'],s['lead']) for s in chosen if s['screen']==1}==set(product(GROUPS,LEADS)))

def inventory(dest):
    verify()
    freeze=json.loads((dest/'冻结.json').read_text())
    check(freeze==dict(parent=PIN,group=GROUP,sha=sha(dest/'C组.csv'),methods=list(ARMS),
         train=list(TRAIN),test=list(TEST),code=pins()),'training freeze')
    add=json.loads((dest/'追加冻结.json').read_text())
    check(add==dict(plan=sha(HERE/'追加.md'),calc=sha(Path(__file__).with_name('motion_impulse.py')),
            evidence=[sha(dest/name) for name in ('回放.csv','轮地.csv','垂直动量.csv')]),'impulse freeze')
    check(json.loads((dest/'沉降冻结.json').read_text())==dict(ancestor=sha(dest/'追加冻结.json'),
         sha=sha(dest/'沉降C组.csv'),plan=sha(HERE/'沉降计划.md'),calc=sha(Path(__file__).with_name(
         'motion_settle.py')),methods=list(BRANCHES),train=list(TRAIN),test=list(TEST)),'depth freeze')
    load=lambda key:read(dest/(key+'.csv'))
    prior={(r['key'],r['lead']):r for r in read(dr.HERE/'正式/回放.csv') if r['arm']=='base'}
    records=[]
    for name,arms in [('',ARMS),('沉降',BRANCHES)]:
        data=load(name+'回放')
        check([r for r in data if r['key'] in TRAIN]==load(name+'C组'),'changed C')
        rows=paired(data,arms)
        axes=unique(load(name+'逐轴'),FIELDS+('axis',),roster(arms,AXES))
        for i,r in rows.items():
            if r['arm']=='base':
                check(all(prior[i[:2]][k]==r[k] for k in ('trace','target','seed','err','feedback','entry_h',
                             'leg','wheel','gyro','tilt','source')),'anchor')
        for i,a in axes.items():
            check(a['seed']==rows[i[:3]]['seed'] and isfinite(float(a['rmse'])) and 0<=float(a['rmse'])
                <=float(a['peak']) and a['unit']==('rad' if i[-1] in AXES[:12] else 'rad/s'),'axis')
        records.append((rows,axes))
    first=records[0][0]
    hist=unique(load('起点前'),('key','lead','n','axis'),roster(map(str,range(5)),LEGS))
    for i,r in hist.items():
        check(int(r['joint'])<=int(r['stamp'])<=int(r['seed']) and int(r['latest'])<=int(r['joint'])
            and r['seed']==first[i[:2]+('base',)]['seed'],'history timestamps')
    est=unique(load('支撑估计'),FIELDS,roster(LOADS))
    for i,r in est.items():
        check(abs(sum(float(r[x]) for x in LEGS)-float(r['base_z'])-float(r['delta_z']))<1.e-8 and
             r['vz']==first[i]['vz'],'estimate')
    wheel=unique(load('轮地'),FIELDS+('leg',),roster(ARMS,LEGS))
    impulse=unique(load('垂直动量'),FIELDS,roster((*ARMS,'persist')))
    for i,r in impulse.items():
        check(all(isfinite(float(r[k])) for k in ('force_err','last_err','dv_err')),'impulse finite')
        if i[-1]!='persist':
            check(abs(sum(float(wheel[i+(leg,)]['first20']) for leg in LEGS)-float(r['sim_force']))<1.e-6
                 and abs(float(r['closure_n']))<1.,'support check')
    virtual=unique(load('已知支撑'),FIELDS+('window',),roster(SYN,map(str,range(4))))
    for i,r in virtual.items():
        ref=virtual[i[:2]+('base',i[-1])]
        check(all(ref[k]==r[k] for k in ('true_vz','load_total','true_diag','seed','end')) and
            abs(float(r['vz'])-float(r['true_vz'])-float(r['velocity_error']))<=1.e-12,'known load')
    scan=unique(load('前窗扫描'),('key','lead','mm'),roster(map(str,range(16))))
    for i,r in scan.items():
        check(max(int(r[k]) for k in ('latest_joint','latest_mit','latest_step','latest_imu'))
              ==int(r['seed']) and int(r['earliest'])<int(r['start'])<int(r['seed']),'depth history')
    for i in prior:
        trials=[scan[i+(str(k),)] for k in range(16)]
        best=min(trials,key=lambda r:abs(float(r['average'])-float(r['target'])))
        r=records[1][0][i+('carry',)]
        check(sum(int(x['chosen']) for x in trials)==1 and best['chosen']=='1' and best['mm']==r['chosen']
            and best['gap']==r['gap'] and best['vz']==r['vz'],'chosen depth')
    return records,virtual,impulse,scan

def score(group,keys,lead,rows,axes,arms,impulse,require_support):
    totals=[]
    per_axis=[]
    indices=lambda arm:[(k,str(lead),arm) for k in keys]
    for arm in arms:
        ix=indices(arm)
        current=[rows[i] for i in ix]
        dyn=[impulse[i] for i in ix]
        vals={a:avg([axes[i+(a,)] for i in ix],'rmse') for a in AXES}
        errs={r['key']:float(r['abs_deg']) for r in current}
        force=absolute(dyn,'force_err')
        dv=absolute(dyn,'dv_err')
        if arm=='base':ref=vals;old=errs;old_f=force;old_dv=dv
        ratios={a:v/ref[a] for a,v in vals.items()}
        worst=max(AXES,key=ratios.get)
        peak=max(float(r['peak_tilt']) for r in current)
        tag=dict(group=group,lead=lead,arm=arm,n=len(keys))
        basic=gate(old,errs,ref,vals,peak)
        phys=force<old_f and dv<old_dv
        totals.append(dict(**tag,**{a:avg(current,a) for a in ('abs_deg','leg','wheel','tilt','gyro','yaw_rms')},
             peak=peak,improved=sum(errs[k]<old[k] for k in keys),within_one=sum(v<=1 for v in errs.values()),
             max_deg=max(errs.values()),worst_key=max(errs,key=errs.get),worst_axis=worst,ratio=ratios[worst],
             mae180=absolute(current,'err180'),mae_entry=absolute(current,'entry_h'),force=force,dv=dv,
             basic=int(basic),physical=int(phys),screen=int(basic and (phys or not require_support))))
        per_axis.extend(dict(**tag,axis=a,unit=axes[ix[0]+(a,)]['unit'],rmse=vals[a],
             baseline=ref[a],ratio=ratios[a]) for a in AXES)
    return totals,per_axis

def aggregate(dest):
    pairs,virtual,impulse,scan=inventory(dest)
    summaries=[]
    axis_means=[]
    selftest=[]
    physics=[]
    for label,keys in [('All',KEYS),*GROUPS.items()]:
        for lead in (0,*LEADS):
            leads=LEADS if lead==0 else [lead]
            for arm in SYN:
                records=[virtual[key,str(l),arm,str(j)] for key in keys for l in leads for j in range(4)]
                force=arm in ('dynamic','static','equal')
                selftest.append(dict(group=label,lead=lead,arm=arm,n=len(records),
                    speed_mae=absolute(records,'velocity_error'),wheel_mae=absolute(records,'load_mae') if force else None,
                    diagonal=sum(float(r['true_diag'])*float(r['pred_diag'])>0 for r in records) if force else None))
            for phase,arms,(rows,axes) in zip(('M5','M8'),(ARMS,BRANCHES),pairs,strict=True):
                src=impulse if phase=='M5' else rows
                for arm in (arms if phase=='M8' else (*arms,'persist')):
                    records=[src[key,str(l),arm] for key in keys for l in leads]
                    ref=[impulse[key,str(l),'base'] for key in keys for l in leads]
                    physics.append(dict(phase=phase,group=label,lead=lead,arm=arm,n=len(records),
                        real_proxy=avg(ref,'after_force'),force=avg(records,'sim_force'),
                        force_mae=absolute(records,'force_err'),last_mae=absolute(records,'last_err'),
                        dv_mae=absolute(records,'dv_err'),dv_sign=sum(
                             float(a['sim_dv'])*float(b['after_dv'])>0 for a,b in zip(records,ref,strict=True)),
                        angle_mae=avg([rows[key,str(l),arm] for key in keys for l in leads],'abs_deg')
                                   if arm!='persist' else None))
                if lead!=0 and label!='All':
                    scores,means=score(label,keys,lead,rows,axes,arms,src,phase=='M8')
                    summaries.extend(dict(phase=phase,**s) for s in scores)
                    axis_means.extend(dict(phase=phase,**s) for s in means)
    result={}
    for phase,arms in [('M5',ARMS),('M8',BRANCHES)]:
        table=[x for x in summaries if x['phase']==phase]
        result[phase]={a:dict(angle=sum(x['basic'] for x in table if x['arm']==a),
                 physical=sum(x['physical'] for x in table if x['arm']==a),
                 both=sum(x['physical']*x['basic'] for x in table if x['arm']==a),
                 all_pass=acceptable(table,a)) for a in arms[1:]}
    syn={r['arm']:r for r in selftest if r['group']=='All' and r['lead']==0}
    ready=syn['dynamic']['wheel_mae']<syn['static']['wheel_mae'] and syn['dynamic']['speed_mae']<syn['base']['speed_mae']
    details=[]
    for l in sorted(LEADS):
        for phase,arms,(rows,axes) in zip(('M5','M8'),(ARMS,BRANCHES),pairs,strict=True):
            for a in arms:
                i=('D9',str(l),a)
                r=rows[i]
                data=impulse[i] if phase=='M5' else r
                ref=impulse['D9',str(l),'base']
                details.append(dict(phase=phase,lead=l,arm=a,observed=r['measured'],err=r['err'],err180=r['err180'],
                    entry_h=r['entry_h'],vz=r['vz'],gap=r.get('gap',0),force=data['sim_force'],dv=data['sim_dv'],
                    real_proxy=ref['after_force'],raw_dv=ref['after_dv'],prior_proxy=ref['before_force']))
    chosen=[s for s in scan.values() if s['chosen']=='1']
    verdict=dict(device='P30W-C0-HW0D3',model='SR9',train=TRAIN,development=TEST,aborted=sorted(ABORT),
         primary={'M5':'dynamic','M8':'carry'},simulation_check=ready,all_screens=result,
         matching_arms=[phase+'/'+a for phase,arms in result.items() for a,score in arms.items()
                         if score['all_pass'] and (phase=='M8' or ready)],
         unique_recordings=len(KEYS),starts=52,repeat_baselines=52,rollouts=728,distinct_designs=676,
         joint_rows=len(axis_means),raw_axis_rows=11648,forced_depths=len(scan),physics_windows=208,
         profile_at_0_mm=sum(s['mm']=='0' for s in chosen),profile_at_15_mm=sum(s['mm']=='15' for s in chosen),
         closure_max_n=max(abs(float(r['closure_n'])) for r in impulse.values() if r['arm']!='persist'),
         post_time_error_us=max(abs(1.e6*float(r['after_seconds'])-20000) for r in impulse.values()),
         tilt_error_max_deg=max(float(r['peak_tilt']) for pp in pairs for r in pp[0].values()),
         trained=False,new_real=False,independent=False,changed_default=False,deploy=False)
    for name,data in [('自检汇总',selftest),('汇总',summaries),('逐轴汇总',axis_means),
                      ('支撑汇总',physics),('D9',details)]:
        save(dest/(name+'.csv'),data)
    write(dest/'判定.json',verdict)
    return verdict

def grade(dest):
    aggregate(dest)
    from .motion_route import route
    route(dest)
    from .motion_document import document
    document(dest)

if __name__=='__main__':grade(Path(sys.argv[1]))
