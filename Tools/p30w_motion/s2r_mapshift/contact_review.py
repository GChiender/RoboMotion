"""Recompute interval impulses and independently verify all grouped screens."""
from math import isfinite
from statistics import mean,median
from itertools import product
from s2r_endtour.motion_grade import GROUPS,paired,score,roster,unique,avg,absolute
from s2r_obstruction.motion_review import reasons
from .contact_run import (ARMS,AXES,LEADS,LEGS,TRAIN,TEST,TABLES,MS,HERE,read,save,write,check,
                         Path,freeze,verify,sha,json,sys,np,mj,pins,prev)

def split(base,at_fixed_height,repositioned):
    check(all(isfinite(x) for x in (base,at_fixed_height,repositioned)),'invalid contrast')
    return at_fixed_height-base,repositioned-at_fixed_height,repositioned-base

def phase(f,k,n):
    if not n:
        check(k==-1 and abs(f)<1.e-8,'unloaded')
        return None
    check(isfinite(f) and f>0 and 0<=k<40 and 0<n<=40-k,'contact counts')
    return .5*k

def terms(t,a):
    return sum((b-c)*.5e-9*(x+y) for b,c,x,y in zip(t[1:],t,a[1:],a))

def validation(dest):
    verify()
    check(json.loads((dest/'冻结.json').read_text())==freeze(dest),'C changed')
    tables={k:read(dest/(k+'.csv')) for k in TABLES}
    for name,data in tables.items():
        check(read(dest/('C组'+name+'.csv'))==[r for r in data if r['key'] in TRAIN],'C drift '+name)
    key=('key','lead')
    rigid=('raw','aligned')
    rows=paired(tables['回放'],ARMS)
    axes=unique(tables['逐轴'],key+('arm','axis'),roster(ARMS,AXES))
    forces=unique(tables['轮载'],key+('arm','leg'),roster(ARMS,LEGS))
    chosen=unique(tables['初态'],key+('source',),roster(rigid))
    hist=unique(tables['前窗'],key+('source','k'),roster(rigid,map(str,range(9))))
    trials=unique(tables['候选'],key+('source','trial'),roster(rigid,map(str,range(256))))
    for i,r in rows.items():
        for k in ('force','dv'):
            check(abs(float(r['sim_'+k])-float(r['real_'+k])-float(r[k+'_err']))<1e-10 and
                r['real_'+k]==rows[i[:2]+('base',)]['real_'+k],'target')
        subset=[forces[i+(g,)] for g in LEGS]
        check(abs(sum(float(x['first20_n']) for x in subset)-float(r['sim_force']))<1.e-7 and
              abs(min(float(x['gap_mm']) for x in subset)-1000*float(r['gap']))<1.e-7,'wheels')
        for x in subset:phase(float(x['first20_n']),int(x['first_step']),int(x['active']))
        for group,names,unit in [('leg',AXES[:12],'rad'),('wheel',AXES[12:],'rad/s')]:
            members=[axes[i+(n,)] for n in names]
            check(all(x['unit']==unit and x['seed']==r['seed'] and 0<=abs(float(x['bias']))<=float(x['rmse'])+1e-10
                      and float(x['rmse'])<=float(x['peak'])+1e-10 for x in members),'axis units')
            check(abs(mean(float(x['rmse'])**2 for x in members)**.5-float(r[group]))<1e-10,'axis RMS')
    for i,r in chosen.items():
        track=[hist[i+(str(k),)] for k in range(9)]
        seed=int(r['seed'])
        check(all(0<=int(x['stamp'])-int(x['joint'])<=4*MS and
                  int(x['oldest'])<=int(x['newest'])<=int(x['stamp'])<=seed for x in track) and
              int(track[-1]['stamp'])==seed,'history')
        for n,s in enumerate(('early','late')):
            window=track[n*4:n*4+5]
            t=[int(x['stamp']) for x in window]
            dv=terms(t,[float(x['accel_z'])+9.81 for x in window])
            mass=float(track[0]['mass'])
            measured=mass*(dv+float(window[-1]['relative_velocity'])-float(window[0]['relative_velocity']))
            force=terms(t,[float(x['normal']) for x in window])
            check(abs(measured-float(r[s+'_target']))<1.e-8 and abs(force-float(r[s]))<1.e-8,'impulse')
        tests=[trials[i+(str(k),)] for k in range(256)]
        for k,x in enumerate(tests):
            check(all(x[f+'_target']==r[f+'_target'] for f in ('early','late')) and
               k==int(x['early_mm'])*16+int(x['late_mm']) and
               abs((float(x['early'])-float(x['early_target']))**2+
                   (float(x['late'])-float(x['late_target']))**2-float(x['error2']))<1.e-7,'grid')
        rank=sorted(tests,key=lambda x:float(x['error2']))
        check(sum(int(x['chosen']) for x in tests)==1 and rank[0]['trial']==r['best'] and rank[0]['chosen']=='1'
              and rank[1]['error2']==r['next_error2'],'optimality')
        target=rows[i[:2]+('solved' if i[2]=='raw' else 'aligned',)]
        check(rank[0]['final_z']==target['height']==r['z'] and rank[0]['final_vz']==target['vz']==r['vz'],'selected')
    return rows,axes,forces,chosen

def tables(dest):
    rows,axes,forces,chosen=validation(dest)
    summary=[];axis_means=[]
    for label,keys in GROUPS.items():
        for lead in sorted(LEADS):
            totals,ax=score(label,keys,lead,rows,axes,ARMS,rows,True)
            for r in totals:
                flags=reasons(totals[0],r)
                check(r['screen']==int(not flags),'gate')
                summary.append(dict(**r,fail=','.join(flags) if r['arm']!='base' else 'reference'))
            axis_means.extend(ax)
    overall=[]
    for a in ARMS:
        group=[r for r in summary if r['arm']==a]
        records=[r for i,r in rows.items() if i[2]==a]
        check(len(group)==12 and len(records)==52,'denominator')
        overall.append(dict(arm=a,n=len(records),screen=sum(r['screen'] for r in group),
             basic=sum(r['basic'] for r in group),physics=sum(r['physical'] for r in group),
             force=absolute(records,'force_err'),dv=absolute(records,'dv_err'),mae=avg(records,'abs_deg'),
             worst=max(float(r['abs_deg']) for r in records),leg=avg(records,'leg'),wheel=avg(records,'wheel'),
             gyro=avg(records,'gyro'),tilt=avg(records,'tilt'),peak=max(float(r['peak_tilt']) for r in records),
             start_v=absolute(records,'vz'),depth_mm=-1000*avg(records,'gap')))
    values=[]
    for k,lead in product(TRAIN+TEST,sorted(LEADS)):
        base=(k,str(lead))
        for label,first,last in (('FR','fr_frozen_height','fr_pose'),('legs','frozen_height','aligned_pose')):
            lines=[rows[base+(a,)] for a in ('base',first,last)]
            check(lines[0]['height']==lines[1]['height'],'hold world height')
            df=[forces[base+(a,'FR')] for a in ('base',first,last)]
            a,b,c=split(*(float(x['sim']) for x in lines))
            values.append(dict(key=k,lead=lead,group=label,at_fixed_deg=a,reset_deg=b,total_deg=c,
                height_mm=1000*(float(lines[2]['height'])-float(lines[0]['height'])),
                base_force=float(lines[0]['sim_force']),at_fixed_force=float(lines[1]['sim_force']),
                reset_force=float(lines[2]['sim_force']),base_fr=float(df[0]['first20_n']),
                at_fixed_fr=float(df[1]['first20_n']),reset_fr=float(df[2]['first20_n'])))
    details=[]
    for lead,arm in product(sorted(LEADS),ARMS):
        i=('D9',str(lead),arm)
        r=rows[i]
        wheel={g:float(forces[i+(g,)]['first20_n']) for g in LEGS}
        details.append({k:r[k] for k in ('lead','arm','measured','sim','err','gap','vz','real_force','sim_force',
                       'real_dv','sim_dv','leg','wheel','gyro')}|wheel)
    verdict=dict(device='P30W-C0-HW0D3',model='SR9',train=list(TRAIN),development=list(TEST),
        new_real=False,independent=False,trained=False,deploy=False,changed_default=False,
        primary='solved',segments=len(TRAIN+TEST),starts=52,physical_replays=len(rows),anchors=52*4,
        axis_rows=len(axes),wheel_rows=len(forces),grids=len(chosen),probes=len(chosen)*256*9,
        boundary=[sum(int(r['late_mm']) in (0,15) for i,r in chosen.items() if i[2]==x) for x in ('raw','aligned')],
        passed=[r['arm'] for r in overall if r['screen']==12],screens={r['arm']:r['screen'] for r in overall},
        code=pins(),frozen=sha(dest/'冻结.json'),mujoco=mj.__version__,numpy=np.__version__)
    return {'汇总':summary,'逐轴汇总':axis_means,'D9':details,'方法':overall,'分离':values},verdict

def audit(dest,write_out):
    results,report=tables(dest)
    if write_out:
        for k,v in results.items():save(dest/(k+'.csv'),v)
        write(dest/'判定.json',report)
    check(json.loads((dest/'判定.json').read_text())==report,'verdict')
    for k,v in results.items():
        check(read(dest/(k+'.csv'))==[{x:str(y) for x,y in r.items()} for r in v],'readback '+k)
    print('reviewed',report['physical_replays'],report['screens'],flush=True)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2:]==['--write'])
