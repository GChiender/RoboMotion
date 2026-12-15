"""Offline summary. Keep mixed and held conditions visible, preserve each response."""
from pathlib import Path
import json,csv,sys
import numpy as np
from .contact_roll import versions_now,require,e,q,LABELS
from .contact_grid import BASE,GRID,settings,matrix,interaction,shape


def read(file):
    with file.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))


def totals(out,tag,cases,locked):
    rows=read(out/(tag+'转向.csv'))
    detail=read(out/(tag+'分轴.csv'))
    data=[]
    for index,(mu,loss,ratio) in enumerate(settings()):
        for given in ('0','1'):
            def subset(items):return [r for r in items if r['slot']==str(index) and r['given']==given]
            select=subset(rows);axes=subset(detail)
            require(tuple(r['case'] for r in select)==cases and len(axes)==76,'count')
            require(all(float(r['mu'])==mu and float(r['friction'])==loss and float(r['ratio'])==ratio for r in select),'slot')
            row=dict(group=select[0]['group'],given=int(given),slot=index,mu=mu,friction=loss,ratio=ratio,
                selected=int((mu,loss,ratio)==(*locked,3.)),diagnostic=int(index>=12))
            for col in ('wheel','gyro','leg','mit','RL50','RR20',*LABELS,'wx','wy','wz'):
                row[col]=np.mean([float(r[col]) for r in select])
            row['worst_wheel']=max(float(r['rmse']) for r in axes if r['axis'].endswith('foot_joint'))
            for col in ('first','later','clip'):row[col]=sum(int(r[col]) for r in select)
            for name,suffix in [('leg',('hip_joint','thigh_joint','calf_joint')),('wheel','foot_joint'),
                              ('gyro',('wx','wy','wz'))]:
                row[name+'_ok']=sum(int(r['screen']) for r in axes if r['axis'].endswith(suffix))
            data.append(row)
    return data


def profiles(out,cases,group):
    rows=[]
    for given in (0,1):
        values={}
        for case in cases:
            with np.load(out/(case+'.npz')) as raw:
                values[case]={key:raw[f'v{given}_{i}'] for i,key in enumerate(GRID)}
        values['all']={k:np.concatenate([values[n][k] for n in cases],axis=0) for k in GRID}
        for case,series in values.items():
            for j,name in enumerate((*LABELS,'all')):
                def sub(x):return x[:,j] if name!='all' else x
                def rms(x):return float(np.mean(sub(x)**2)**.5)
                for dm,df in ((.1,.25),(.2,.75)):
                    a,b=matrix(series,dm,df)
                    stats=shape(sub(a),sub(b))
                    rows.append(dict(group=group,given=given,case=case,wheel_axis=name,step_mu=dm,step_F=df,**stats,
                            joint_low=rms(interaction(series,.5)),joint_high=rms(interaction(series,.9)),
                            effect_low=rms(series[.5,1.5]-series[BASE]),effect_high=rms(series[.9,1.5]-series[BASE]),
                            effect_free=rms(series[.7,0.]-series[BASE])))
    return rows


def score(out):
    dev=json.loads((out/'开发冻结.json').read_text())
    review=json.loads((out/'复查冻结.json').read_text())
    require(dev['versions']==review['versions']==versions_now(),'freeze')
    for cfg in [dev,review]:
        require(all(e.sha(out/f)==h for f,h in cfg['hashes'].items()),'files')
    lock=tuple(dev['selection'])
    groups=totals(out,'开发',q.TRAIN,lock)+totals(out,'复查',q.REVIEW,lock)
    profile=profiles(out,q.TRAIN,'dev')+profiles(out,q.REVIEW,'review')
    require(len(groups)==64 and len(profile)==200 and sum(i['selected'] for i in groups)==4,'count')
    e.table(out/'组间.csv',groups)
    e.table(out/'可辨识性.csv',profile)
    turns=read(out/'开发转向.csv')+read(out/'复查转向.csv')
    contact=read(out/'开发接触.csv')+read(out/'复查接触.csv')
    times=read(out/'开发时移.csv')+read(out/'复查时移.csv')
    require(len(turns)==256 and len(contact)==3072 and len(times)==9216,'matrix')
    check=[]
    for r in turns:
        select=lambda a: all(a[name]==r[name] for name in ('case','given','slot')) and a['wheel_axis']=='RL'
        line,=[a for a in contact if select(a) and a['start_ms']=='50']
        shifts=[a for a in times if select(a)]
        require([int(a['offset_ms']) for a in shifts]==list(range(-4,5)),'shifts')
        require(float(shifts[4]['gap'])==float(line['wide_gap']) or
                abs(float(shifts[4]['gap'])-float(line['wide_gap']))<1e-10,'zero offset')
        check.append({k:line[k] for k in ('group','case','given','slot','mu','friction','ratio','sim_contact',
                    'loss_gap','wide_gap','utilization','near_limit','sim_N')}|
                    dict(RL50=r['RL50'],best_shift_gap=min(float(y['gap']) for y in shifts),
                         worst_shift_gap=max(float(y['gap']) for y in shifts)))
    e.table(out/'左后重点.csv',check)
    receipt=dict(runs=256,autonomous=128,given=128,primary=192,diagnostic=64,
              previous_exact=32,selected=lock,leave_one=dev['leave_one'],applied=False,
              balance_max=max(float(r['sim_closure_peak']) for r in contact),
              hashes={a.name:e.sha(a) for a in sorted(out.iterdir()) if a.is_file()})
    e.write(out/'回执.json',receipt)
    print(len(groups),len(profile),receipt['balance_max'])


if __name__=='__main__':score(Path(sys.argv[1]))
