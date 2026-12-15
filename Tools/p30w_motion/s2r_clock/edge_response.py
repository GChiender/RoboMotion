"""MIT command to the first direction-consistent measured threshold crossing only."""
from unittest.mock import patch
from collections import Counter
import csv,json,sys
from pathlib import Path
import numpy as np
import joint_response as jr
from .edge import (MS,AXES,C,D,STATE,TARGET,eligible,transitions,load,clocks,need,sha,table,write,HERE,TESTS)


def onset(w,i,factor):
    v=w['target'];stamp=w['target_send_ns'][i]
    changes=[]
    for j in range(16):
        ids=np.flatnonzero(v[i,j,:6]!=v[i-1,j,:6])
        if len(ids):
            changes.append(dict(joint=AXES[j],field=TARGET[ids[0]],send_ns=int(stamp),
                                mono_ns=int(w['target_mono_ns'][i])))
    with patch.object(jr,'FLOOR',jr.FLOOR*factor):
        records=jr.estimate_response(w,{'changes':changes})['joints']
    results={r['joint']:r['real'] for r in records}
    return [results.get(name,dict(status='no_change')) for name in AXES]


def turn(w,episode):
    name,a,b,i,j=episode
    t=w['target_send_ns'];u=w['target'];st=w['state_send_ns']
    z=w['state']
    masks,axis=transitions(u)
    quiet,alone=eligible(t,masks)
    heads={k:onset(w,i,k) for k in (1.,.5,2.)}
    out=[];sensitivity=[]
    for k,joint in enumerate(AXES):
        wheel=k%4==3
        active=axis[:,k].copy()
        active[:i]=False;active[j:]=False
        indices=np.where(active)[0]
        middle=(t>=a+1000*MS)&(t<b-1000*MS)&active
        two=int(sum(middle&quiet[:,k]))
        v=heads[1.][k]
        candidate=v['status']=='estimated' and (not wheel or v['channel']=='dq')
        prev=np.where(masks[:i,k])[0]
        row=dict(turn=name,joint=joint,request_ns=a,zero_ns=b,mit_ns=t[i],release_ns=t[j],
                 start_ms=(t[i]-a)/MS,exit_after_zero_ms=(t[j]-b)/MS,
                 baseline_ms=(t[i]-t[prev[-1]])/MS if len(prev) else None,
                 same_updates=int(sum(masks[i])),same_primary=int(sum(axis[i])),
                 same_axis_hold30=int(quiet[i,k]),updates=len(indices),central_updates=int(sum(middle)),
                 qdq_hold30=int(sum(active&quiet[:,k])),central_hold30=two,
                 one_axis_held=int(sum(active&alone[:,k])),isolated=int(candidate and alone[i,k]),
                 onset_status=v['status'],observable=int(candidate),channel=v.get('channel'),
                 threshold_q=v.get('q_threshold_rad'),threshold_dq=v.get('dq_threshold_rad_s'),
                 baseline_demand_delta=v.get('command_effort_change_nm_at_baseline'))
        for factor,results in heads.items():
            q=results[k]
            sensitivity.append(dict(turn=name,joint=joint,mit_ns=t[i],floor_factor=factor,status=q['status'],
                 channel=q.get('channel'),upper_ms=q.get('delay_ms'),threshold_dq=q.get('dq_threshold_rad_s')))
        if candidate:
            lo,hi=v['interval_ms'];on=v['first_feedback_ns']
            cidx=st.searchsorted(on)
            row.update(lower_ms=lo,upper_ms=hi,width_ms=hi-lo,
                  first_ns=on,confirm_ns=v['confirmation_ns'],confirm_ms=(v['confirmation_ns']-t[i])/MS,
                  previous_ns=st[cidx-1],previous_dq=z[cidx-1,k,1],first_dq=z[cidx,k,1],
                  request_first_ms=(on-a)/MS,host_ms=(w['state_mono_ns'][cidx]-w['target_mono_ns'][i])/MS,
                  half_ms=heads[.5][k].get('delay_ms'),double_ms=heads[2.][k].get('delay_ms'))
        out.append(row)
    return out,sensitivity


def compare(rows,legacy):
    with legacy.open(encoding='utf-8-sig') as f:
        old={(int(x['command_ns']),x['axis']):x for x in csv.DictReader(f)
             if x['test'] in ('连续','右转重置','aborted') and x['real_status']=='estimated'}
    fresh={(int(r['mit_ns']),r['joint']):r for r in rows if r['observable']}
    for k,r in fresh.items():
        if k not in old:continue
        prior=old[k]
        need(r['channel']==prior['real_channel'] and r['first_ns']==int(prior['real_first_feedback_ns'])
             and r['confirm_ns']==int(prior['real_confirmation_ns']),'historical disagreement')
        np.testing.assert_allclose([r['lower_ms'],r['upper_ms']],json.loads(prior['real_interval_ms']),rtol=0,atol=1e-10)
    compact=lambda keys:[[int(x),y] for x,y in sorted(keys)]
    return dict(old=len(old),fresh=len(fresh),agreed=len(old.keys()&fresh.keys()),
                legacy_only=compact(old.keys()-fresh.keys()),fresh_only=compact(fresh.keys()-old.keys()))


def aggregate(rows):
    out=[]
    for joint in AXES:
        all_rows=[r for r in rows if r['joint']==joint]
        for family in ['C','D','both']:
            data=[v for v in all_rows if family=='both' or v['turn'].startswith(family)]
            good=[v for v in data if v['observable']]
            errors=Counter(r['onset_status'] for r in data if not r['observable'])
            out.append(dict(joint=joint,scope=family,attempts=len(data),observed=len(good),
              low_min_ms=min((r['lower_ms'] for r in good),default=None),
              upper_min_ms=min((r['upper_ms'] for r in good),default=None),
              upper_median_ms=np.median([r['upper_ms'] for r in good]) if good else None,
              upper_max_ms=max((r['upper_ms'] for r in good),default=None),
              updates=sum(v['updates'] for v in data),central_updates=sum(v['central_updates'] for v in data),
              hold30=sum(v['qdq_hold30'] for v in data),central_hold30=sum(v['central_hold30'] for v in data),
              independent=sum(v['one_axis_held'] for v in data),
              missing=' '.join(f'{k}={n}' for k,n in sorted(errors.items()))))
    return out


def run(inputs,legacy,out):
    groups,files=load(inputs)
    streams=[];gaps=[];timing=[];trace=[];records=[];varied=[]
    for group,raw,spans in groups:
        info,errors,rows,turns,details=clocks(group,raw,spans)
        streams.append(info);gaps+=errors;timing+=rows;trace+=details
        for episode in turns:
            main,aux=turn(raw,episode)
            records+=main;varied+=aux
    need(len(records)==128 and {r['turn'] for r in records}==set(C+D),'missing observations')
    cross=compare(records,legacy)
    root=inputs[0].parents[3]
    code=[*sorted(HERE.glob('edge*.py')),*sorted(TESTS.glob('test*.py')),Path(jr.__file__),TESTS/'plan.md']
    report=dict(historical=cross,fields=TARGET,axes=AXES,board_gap_ms=4,host_gap_ms=20,
        groups=[*C,*D],observed=sum(v['observable'] for v in records),
        isolated=sum(v['isolated'] for v in records),status=Counter(v['onset_status'] for v in records),
        script={str(k.relative_to(HERE.parents[2])):sha(k) for k in code},
        data={str(k.relative_to(root)):sha(k) for k in [*files,legacy]},
        versions={'python':sys.version.split()[0],'numpy':np.__version__})
    print(report['status'],report['historical'])
    out.mkdir()
    for title,items in [('心跳',streams),('时间异常',gaps),('格点',timing),('全片更新',trace),
            ('起转128',records),('过阈区间',[r for r in records if r['observable']]),
            ('逐轴统计',aggregate(records)),('门槛敏感性',varied)]:
        table(out/(title+'.csv'),items)
    write(out/'校验.json',report)


if __name__=='__main__':
    *inputs,legacy,out=map(Path,sys.argv[1:])
    run(inputs,legacy,out)
