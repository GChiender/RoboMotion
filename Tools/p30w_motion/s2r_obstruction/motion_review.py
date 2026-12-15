"""Independent table checks and report inputs for the causal restart study."""
from math import isfinite
from statistics import mean
from itertools import product
from s2r_endtour.motion_grade import GROUPS,paired,score,roster,unique,avg,absolute
from .motion_run import (HERE,prior,pins,verify,read,save,write,freeze,TRAIN,TEST,ABORT,AXES,ARMS,
    PHYSICAL,TABLES,PHASES,LEADS,MS,STEP,check,sha,states,representative,Path,json,sys,np,mj)

def reasons(base,r):
    fields=('abs_deg','max_deg','force','dv')
    check(all(isfinite(d[k]) and d[k]>=0 for k in fields for d in (base,r))
          and all(isfinite(r[k]) and r[k]>=0 for k in ('ratio','peak')), 'invalid group metric')
    flags=[k for k in fields if (r[k]>base[k] if k=='max_deg' else r[k]>=base[k])]
    if r['ratio']>1.10:flags.append('ratio')
    if r['peak']>=15:flags.append('peak')
    return flags

def numeric(r,*keys):
    return [float(r[k]) for k in keys]

def audit(dest):
    verify()
    check(json.loads((dest/'冻结.json').read_text())==freeze(dest),'C frozen')
    tables={k:read(dest/(k+'.csv')) for k in TABLES}
    for name,data in tables.items():
        check(read(dest/('C组'+name+'.csv'))==[r for r in data if r['key'] in TRAIN],'C changed '+name)
    fields=('key','lead')
    rows=paired(tables['回放'],ARMS)
    axes=unique(tables['逐轴'],fields+('arm','axis'),roster(ARMS,AXES))
    pre=unique(tables['前窗'],fields+('warm',),roster(PHASES[1:]))
    spans=unique(tables['区间'],fields,roster())
    refs={(r['key'],r['lead'],r['arm']):r for r in read(prior.HERE/'正式/沉降回放.csv')
          if r['arm'] in ('base','gap')}
    for i,r in rows.items():
        check(all(isfinite(float(r[k])) for k in
                  ('sim_force','sim_dv','force_err','dv_err','last_err','real_force','real_dv','gap','vx','vy')),
              'finite')
        for k in ('force','dv'):
            check(abs(float(r['sim_'+k])-float(r['real_'+k])-float(r[k+'_err']))<1.e-10
                  and r['real_'+k]==rows[i[:2]+('base',)]['real_'+k], 'post-support')
        if i in refs:
            check(all(r[k]==refs[i][k] for k in ('seed','hold','trace','source','target','measured','sim','err',
                    'leg','wheel','force_err','dv_err','sim_dv','sim_force')),'reference')
        if i[2]!='middle':check(r['chosen']==i[2],'physical arm')
        for cohort,names in (('leg',AXES[:12]),('wheel',AXES[12:])):
            errors=[]
            for a in names:
                axis=axes[(*i,a)]
                check(axis['seed']==r['seed'] and axis['unit']==('rad' if cohort=='leg' else 'rad/s')
                      and 0<=abs(float(axis['bias']))<=float(axis['rmse'])+1.e-10
                      and float(axis['rmse'])<=float(axis['peak'])+1.e-10,'joint data')
                errors.append(float(axis['rmse'])**2)
            check(abs(mean(errors)**.5-float(r[cohort]))<1.e-10,'axis RMS')
    for i,r in spans.items():
        past=[]
        for name in PHASES[1:]:
            h=pre[(*i,name)]
            seed,begin,joint,last,steps,rem=(int(h[k]) for k in
                ('seed','begin','joint','last_mit','steps','remaining_ns'))
            check(seed==int(r['seed']) and 0<=begin-joint<=4*MS and begin<last<seed
                  and 0<=rem<STEP and begin+steps*STEP+rem==seed,'warm clock')
            state=numeric(h,'gap','vx','vy','vz')
            check(state==numeric(rows[(*i,name)],'gap','vx','vy','vz'),'continuous')
            past.append(state)
        proposal=states(np.array(past))
        for key,params in proposal.items():
            check(np.max(np.abs(numeric(rows[(*i,key)],'gap','vx','vy','vz')-np.asarray(params)))<1.e-9,
                  'median initialization')
        candidates=[(k,float(rows[(*i,k)]['sim'])) for k in PHASES]
        winner=representative(candidates)
        lower,upper=min(v for k,v in candidates),max(v for k,v in candidates)
        check(float(r['low'])==lower and float(r['high'])==upper and float(r['span'])==upper-lower and
              r['measured']==rows[(*i,'base')]['measured'] and int(r['inside'])==int(lower<=float(r['measured'])<=upper)
              and r['chosen']==winner and rows[(*i,'middle')]==dict(rows[(*i,winner)],arm='middle'),'whole path')
        for axis in AXES:
            check(axes[(*i,'middle',axis)]==dict(axes[(*i,winner,axis)],arm='middle'),'whole axis')
    return rows,axes,pre,spans

def tables(dest):
    rows,axes,pre,spans=audit(dest)
    summary=[]
    axis_means=[]
    for label,keys in GROUPS.items():
        for lead in sorted(LEADS):
            totals,ax=score(label,keys,lead,rows,axes,ARMS,rows,True)
            for r in totals:
                flags=reasons(totals[0],r)
                check(r['screen']==int(not flags),'independent gate')
                summary.append(dict(**r,fail=','.join(flags) if r['arm']!='base' else 'reference'))
            axis_means.extend(ax)
    details=[]
    overall=[]
    sensitivity=[]
    for arm in ARMS:
        data=[r for i,r in rows.items() if i[2]==arm]
        passed=[r for r in summary if r['arm']==arm]
        check(len(data)==52 and len(passed)==12,'cohort')
        ranges=[]
        for key in TRAIN+TEST:
            angles=[float(rows[key,str(l),arm]['sim']) for l in LEADS]
            spread=max(angles)-min(angles)
            ranges.append(spread)
            sensitivity.append(dict(arm=arm,key=key,min_deg=min(angles),max_deg=max(angles),swing=spread))
        overall.append(dict(arm=arm,n=len(data),screen=sum(r['screen'] for r in passed),
             basic=sum(r['basic'] for r in passed),physical=sum(r['physical'] for r in passed),
             mean_swing=mean(ranges),mae=avg(data,'abs_deg'),worst=max(float(r['abs_deg']) for r in data),
             force=absolute(data,'force_err'),dv=absolute(data,'dv_err'),leg=avg(data,'leg'),
             wheel=avg(data,'wheel'),tilt=avg(data,'tilt'),gyro=avg(data,'gyro'),
             max_tilt=max(float(r['peak_tilt']) for r in data),
             improved=sum(float(r['abs_deg'])<float(rows[r['key'],r['lead'],'base']['abs_deg']) for r in data),
             within_one=sum(float(r['abs_deg'])<=1 for r in data)))
        for lead in sorted(LEADS):
            r=rows['D9',str(lead),arm]
            details.append({k:r[k] for k in ('lead','arm','chosen','measured','sim','err','entry_h','gap','vz',
                                                'real_force','sim_force','real_dv','sim_dv','leg','wheel','gyro')})
    verdict=dict(device='P30W-C0-HW0D3',model='SR9',train=list(TRAIN),aborted=list(ABORT),
        development=list(TEST),new_real=False,independent=False,trained=False,changed_default=False,
        deploy=False,primary='median',segments=len(TRAIN+TEST),starts=len(spans),past=len(pre),
        past_bound_ns=max(int(r['remaining_ns']) for r in pre.values()),
        past_zero_ns=sum(int(r['remaining_ns'])==0 for r in pre.values()),
        full_replays=len(spans)*len(PHYSICAL),reused=len(spans),matched_anchors=len(spans)*2,
        support_depth_probes=16*len(spans),axis_rows=len(axes),physical_axis_rows=len(spans)*len(PHYSICAL)*16,
        spans_inside=sum(int(r['inside']) for r in spans.values()),span_mean=avg(spans.values(),'span'),
        passed=[r['arm'] for r in overall if r['screen']==12],screens={r['arm']:r['screen'] for r in overall},
        code=pins(),frozen=sha(dest/'冻结.json'),mujoco=mj.__version__,numpy=np.__version__)
    return {'汇总':summary,'逐轴汇总':axis_means,'D9':details,'方法':overall,'起点敏感性':sensitivity},verdict

def run(dest,create=False):
    data,verdict=tables(dest)
    if create:
        for k,v in data.items():save(dest/(k+'.csv'),v)
        write(dest/'判定.json',verdict)
    for name,records in data.items():
        disk=read(dest/(name+'.csv'))
        check(disk==[{k:str(v) for k,v in r.items()} for r in records], 'table '+name)
    check(json.loads((dest/'判定.json').read_text())==verdict,'summary')
    print(json.dumps(verdict,ensure_ascii=False,indent=2))

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:]==['--write'])
