"""Matched per-trajectory, per-axis and group summaries for the fixed historical cohorts."""
import json,sys,math
from itertools import product
from pathlib import Path
from statistics import mean
from .dynamics_run import (TRAIN,TEST,ABORT,AXES,LEADS,ARMS,read,save,write,require,sha,HERE)
from .dynamics_extra import TRIALS,ADDED
from .dynamics_grade import gate,unique

GROUPS={'C':TRAIN,'C_nonaborted':tuple(k for k in TRAIN if k not in ABORT),'D':TEST}
KEYS=TRAIN+TEST
ARMLIST=(*ARMS,*TRIALS,*ADDED)
FIELDS=('key','lead','arm')

def inventory(dest):
    load=lambda name:read(dest/(name+'.csv'))
    base=json.loads((dest/'冻结.json').read_text())
    extra=json.loads((dest/'垂向冻结.json').read_text())
    for file,digest in [('C组',base['sha']),('回放',extra['source']),('垂向C组',extra['sha']),('惯性C组',extra['extra'])]:
        require(sha(dest/(file+'.csv'))==digest,'frozen '+file)
    require(base['primary']=='round50' and tuple(base['session'])==TRAIN and tuple(base['review'])==TEST and
        extra['preset']==sha(HERE/'追加.md') and extra['acc']==sha(HERE/'惯性计划.md'),'roster')
    for name,digest in {**extra['code'],**base['source']['contract']}.items():
        require(sha(HERE/name if name.endswith('.md') else Path(__file__).with_name(name))==digest,'prior '+name)
    tables=[load(name) for name in ('回放','垂向','惯性')]
    for name,table in zip(('C组','垂向C组','惯性C组'),tables,strict=True):
        require(load(name)==[r for r in table if r['session']=='C'],'C cohort')
    ix=lambda arms,*keys:set(product(KEYS,map(str,LEADS),arms,*keys))
    rows=unique(sum(tables,[]),FIELDS,ix(ARMLIST))
    axes=unique(load('逐轴')+load('垂向逐轴')+load('惯性逐轴'),FIELDS+('axis',),ix(ARMLIST,AXES))
    windows=unique(load('窗口'),FIELDS+('window',),ix(ARMS,('0','20','60','100','180','400')))
    budget=unique(load('分解'),FIELDS+('window',),ix(ARMS,('180','400')))
    for i,r in rows.items():
        anchor=rows[i[:2]+('base',)]
        require(all(r[k]==anchor[k] for k in ('seed','target','source','measured','session','status')) and
                abs(float(r['sim'])-float(r['measured'])-float(r['err']))<1.e-9 and
                abs(abs(float(r['err']))-float(r['abs_deg']))<1.e-9,'paired')
        require(all(math.isfinite(float(r[k])) for k in
            ('closure','tilt','peak_tilt','err180','err','entry_h','leg','wheel','gyro','yaw_rms')),'finite')
        if r['arm'] in ARMS:
            for end,metric in [('180','err180'),('400','err')]:
                check=float(r[metric])
                require(abs(check-float(windows[i+(end,)]['err']))<1.e-8 and
                        abs(check-float(budget[i+(end,)]['total']))<1.e-8,'contact window')
    return rows,axes,windows,budget

def compute(rows,axes):
    scores=[];means=[]
    for group,keys in GROUPS.items():
        for lead in LEADS:
            for arm in ARMLIST:
                indices=[(key,str(lead),arm) for key in keys]
                current=[rows[i] for i in indices]
                vals={a:mean(float(axes[i+(a,)]['rmse']) for i in indices) for a in AXES}
                errs={r['key']:float(r['abs_deg']) for r in current}
                if arm=='base':ref=vals;old=errs
                ratios={a:vals[a]/ref[a] for a in AXES}
                worst=max(AXES,key=ratios.get)
                peak=max(float(r['peak_tilt']) for r in current)
                tag=dict(group=group,lead=lead,arm=arm,n=len(keys))
                avg={a:mean(float(r[a]) for r in current) for a in ('abs_deg','leg','wheel','tilt','gyro','yaw_rms')}
                scores.append(dict(**tag,**avg,peak=peak,improved=sum(errs[k]<old[k] for k in keys),
                    within_one=sum(v<=1 for v in errs.values()),max_deg=max(errs.values()),
                    worst_key=max(errs,key=errs.get),worst_axis=worst,ratio=ratios[worst],
                    mae180=mean(abs(float(r['err180'])) for r in current),
                    mae_entry=mean(abs(float(r['entry_h'])) for r in current),
                    screen=int(gate(old,errs,ref,vals,peak))))
                means.extend(dict(**tag,axis=a,unit=axes[indices[0]+(a,)]['unit'],
                      rmse=vals[a],baseline=ref[a],ratio=ratios[a]) for a in AXES)
    return scores,means

def decision(rows,scores):
    tests={m:{str(l):{s['group']:s['screen'] for s in scores if s['lead']==l and s['arm']==m}
                  for l in LEADS} for m in ARMLIST[1:]}
    passed={m:[int(l) for l,x in results.items() if len(x)==3 and all(x.values())] for m,results in tests.items()}
    return dict(device='P30W-C0-HW0D3',plant='SR9',primary='round50',lead_ms=120,
        control='base',training=list(TRAIN),development=list(TEST),stopped=sorted(ABORT),
        n=len(rows),trials=len(KEYS),axis_rows=16*len(rows),
        gates=tests,all_cohorts_pass=passed,primary_screen=120 in passed['round50'],
        robust=[m for m,l in passed.items() if len(l)==len(LEADS)],deploy=False,
        independent=False,new_real=False,trained=False,changed_default=False,
        numerical_max={k:max(float(r[k]) for r in rows.values()) for k in
             ('collision_um','support_nm','multi','max_gap_mm','penetration_mm','closure','peak_tilt')})

def run(dest):
    rows,axes,windows,budget=inventory(dest)
    scores,means=compute(rows,axes)
    summary=decision(rows,scores)
    differences=list(contacts(dest,rows,windows))
    summary['max_pre_residual']=max(abs(r['residual']) for r in differences)
    text=document(rows,scores,windows,budget,summary)
    save(dest/'汇总.csv',scores)
    save(dest/'首帧冲量差.csv',differences)
    save(dest/'逐轴汇总.csv',means)
    write(dest/'判定.json',summary)
    with (dest/'报告.md').open('x') as f:f.write(text)

def contacts(dest,rows,windows):
    supplement=unique(read(dest/'垂向接触.csv'),FIELDS,
        set(product(KEYS,map(str,LEADS),(*TRIALS,*ADDED))))
    for i,r in rows.items():
        key,lead,arm=i
        baseline=windows[key,lead,'base','0']
        current=windows[i+('0',)] if arm in ARMS else supplement[i]
        require(baseline['end_grid']==current['end_grid'] and baseline['stamp']==current['stamp'] and
            current['real_h']==baseline['real_h'] and r['seed']==baseline['start_grid'],'pre-braking interval')
        h=float(current['sim_h'])-float(baseline['sim_h'])
        delta={k:float(current[k])-float(baseline[k]) for k in ('FL','FR','RL','RR')}
        residual=h-sum(delta.values())
        require(abs(residual)<.03 and abs(h-float(r['entry_h'])+
            float(rows[key,lead,'base']['entry_h']))<1.e-8,'pre-braking torque')
        yield dict(key=key,lead=lead,arm=arm,seed=r['seed'],duration_ms=current['duration_ms'],
                delta_h=h,**delta,residual=residual,shift_err180=float(r['err180'])-
                float(rows[key,lead,'base']['err180']),shift_err400=float(r['err'])-
                float(rows[key,lead,'base']['err']))

NAMES={'base':'原始','round50':'圆角','flat50':'窄直边','vz':'五帧初速','reverse':'反向初速',
       'vzround':'五帧加圆角','comp80':'17 帧加计','comp40':'9 帧加计','raw80':'17 帧几何','combo80':'17 帧加圆角'}

def document(rows,scores,windows,budget,summary):
    stats=['|分组|干预|改善|余转 MAE °|最差 °|1° 内|腿 rad|轮 rad/s|陀螺 rad/s|倾角 °|最差轴增幅|筛查|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for s in scores:
        if s['lead']!=120 or s['arm'] not in ('base','round50','flat50','vz','vzround','comp80'):continue
        group='C 非中止' if s['group']=='C_nonaborted' else s['group']
        status='基准' if s['arm']=='base' else '过' if s['screen'] else '未过'
        stats.append('|{label}|{name}|{improved}/{n}|{abs_deg:.4f}|{max_deg:.4f}|{within_one}/{n}|{leg:.4f}|{wheel:.4f}|{gyro:.4f}|{tilt:.4f}|{pct:.2f}%|{status}|'.format(
            name=NAMES[s['arm']],label=group,pct=100*(s['ratio']-1),status=status,**s))
    detail=['|动作|标签|实测 °|基准误差 °|圆角 °|窄直边 °|五帧 °|反向 °|五帧加圆角 °|17 帧加计 °|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in KEYS:
        ref=rows[key,'120','base']
        values=[float(ref['measured']),*(float(rows[key,'120',a]['err']) for a in
                ('base','round50','flat50','vz','reverse','vzround','comp80'))]
        detail.append('|'+key+'|'+ref['status']+'|'+'|'.join(f'{v:+.4f}' for v in values)+'|')
    sensitivity=['|提前 ms|五帧初速 m/s|基准 °|圆角 °|五帧 °|反向 °|五帧加圆角 °|17 帧加计 °|',
                 '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for l in sorted(LEADS):
        values=[float(rows['D9',str(l),'vz']['vz']),*(float(rows['D9',str(l),a]['err']) for a in
                ('base','round50','vz','reverse','vzround','comp80'))]
        sensitivity.append('|'+str(l)+'|'+'|'.join(f'{v:+.4f}' for v in values)+'|')
    template=(HERE/'解读.md').read_text()
    return template.replace('@@stats@@','\n'.join(stats)).replace('@@detail@@','\n'.join(detail)).replace(
          '@@sensitivity@@','\n'.join(sensitivity))

if __name__=='__main__':run(Path(sys.argv[1]))
