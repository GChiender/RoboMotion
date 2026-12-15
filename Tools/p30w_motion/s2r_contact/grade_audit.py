"""Reconstruct activation, strict scoring and first-window control from sealed simulation histories."""
from collections import Counter
from pathlib import Path
import json,sys
from unittest.mock import patch

import numpy as np
from s2r_recheck.grade_check import assess,export
from s2r_recheck.grade_cross_check import person,EXTRA
from s2r_recheck.grade import NAMES
from .grade import ROOT,KD,gc,terminal,same,require,sha,write,reference_dir,aggregate,select,schedule


def evidence(command,raw,mit,hold,kd):
    walk=np.max(abs(command),axis=1)>1e-10
    wanted=np.maximum.accumulate(walk)&~walk
    require(np.array_equal(hold,wanted),'future or missing activation')
    require(np.all(raw[hold,-4:]==[0,0,0,0,5,60]),'not at rest')
    goal=raw.copy()
    goal[hold,-4:,4]=kd
    require(np.array_equal(mit,goal),'off-contract actuator change')


def window(rates,ms):
    i=80+ms//20
    peak,spin=rates[i-25:i].max(0)
    return float(peak*1000.),float(spin),bool(peak<=.01 and spin<=.05)


def impact(exposed,old,new):
    if not exposed:return '不可比'
    return {(0,1):'新增通过',(1,1):'保持通过',(1,0):'退化',(0,0):'仍失败'}[old,new]


def read(path):
    return json.loads(path.read_text())


def verify_one(src,root,s,e):
    stage,sid,case=e['stage'],e['id'],e['case']
    terrain,kd,cap=e['terrain'],e['kd'],e['cap']
    marker=e['mark']
    key=dict(case=case,stage=stage,layout=sid,terrain=terrain,kd=kd,cap_mm_s=cap)
    path=root/stage/case/sid
    control=path.with_suffix('.control.npz')
    require(sha(control)==e['files'][control.name],'native commands')
    with patch.dict(EXTRA,{case:EXTRA[terrain]}):
        row,replies,wheels=assess(root,root/stage,e,s,160)
    row.update(key)
    for item in replies+wheels:item.update(key)
    base=reference_dir(src/'地形复核01',src/'同刻横穿01',terrain,cap)/sid
    if kd==5:same(base,path,True)
    raw=read(path.with_suffix('.json'))
    events=raw['events']
    with np.load(path.with_suffix('.npz')) as z,np.load(control) as c,np.load(base.with_suffix('.npz')) as ref:
        p,cmd,mit,requested=z['plant'],z['command'],z['mit'],z['requested']
        hold=c['hold']
        evidence(cmd,c['native'],mit,hold,kd)
        started=int(np.flatnonzero(hold)[0])
        for k in ['command','requested','mit','plant']:
            np.testing.assert_array_equal(z[k][:started],ref[k][:started])
        require(started>=30 and np.all(hold[started:240]),'premature change')
        require(requested[:,0].max()<=cap/1000.+1.e-9,'speed changed')
        axes=list(z['axis'])
        wi=[axes.index(leg+'_foot_joint') for leg in NAMES]
        require(sorted(wi)==[12,13,14,15],'wheel order')
        speed=np.hypot(*p[:,7:9].T)
        rates=np.vstack([z['warm_rates'],np.column_stack([speed,abs(p[:,12])])])
    with np.load(path.with_suffix('.contact.npz')) as taps:
        mu,load=taps['mu'][160:],taps['load'][160:]
    trigger=marker['at_ms']
    require(trigger==600==raw['result']['trigger_ms'] and events[3]['requested']==0,'trigger')
    require([v['ms'] for v in events if v['truth']]==list(range(600,2800,200)),'crossing duration')
    require(not requested[30:140].any(),'crossing requests')
    target=raw['tasks'][0]
    left=np.linalg.norm(p[29,:2]-target[1])
    eligible=gc.gate(speed[29],left,target[3])
    gap=np.linalg.norm(p[30:140,:2]-person(marker),axis=1)-.826
    require(abs(gap.min()-row['person_gap_m'])<1.e-10,'world path')
    first=next(v['ms'] for v in events if v['ms']>=600 and v['stop'])
    require(row['stop_ms']==first-600 and
            abs(np.linalg.norm(p[29,:2]-p[first//20-1,:2])-row['stop_m'])<1.e-11,'first stop')
    rebound=next((v['ms'] for v in events if first<v['ms']<=4800 and not v['stop'] and not v['permit']),None)
    passed=int(row['grade_pass'] and eligible)
    require((int(eligible),passed,int(rebound is not None))==(e['admissible'],e['passes'],e['rebound']),'gating')
    diagnostics=[]
    for v in events:
        t=v['ms']
        peak,spin,stopped=window(rates,t)
        require(v['stop']==stopped,'actual 500 ms hold')
        if not t or (t>4800 and v['status']!='REVIEW' and not v['done'] and
                    not (sid=='P39' and terrain=='down_band' and 16000<=t<=21000)):continue
        i=t//20-1
        j=i-24+int(speed[i-24:i+1].argmax()) if t>=500 else i
        diag=dict(**key,ms=t,status=v['status'],reason=v['reason'],permit=int(v['permit']),
            requested=v['requested']+1,stopped=int(stopped),peak_mm_s=peak,spin_rad_s=spin,
            peak_at_ms=(j+1)*20 if t>=500 else None,now_mm_s=speed[i]*1000,
            error_mm=v['em']*1000,yaw_deg=v['ed'],wheel_hold=int(hold[i]),x=p[i,0],y=p[i,1],
            rate_x_mm_s=cmd[i,0]*1000,rate_y_mm_s=cmd[i,1]*1000,rate_yaw_rad_s=cmd[i,2],
            wheel_kd=mit[i,-1,4],peak_vx_mm_s=p[j,7]*1000,peak_vy_mm_s=p[j,8]*1000)
        for k,leg in enumerate(NAMES):
            diag[leg+'_rim_mm_s']=p[i,29+wi[k]]*108
            diag[leg+'_load_N']=load[i,k]
            diag[leg+'_mu']=mu[i,k]
        diagnostics.append(diag)
    # First MuJoCo substep of each 20 ms hold tick only. No measured torque sensor.
    indices=np.flatnonzero(hold)
    omega=p[indices-1,-4:]
    effort=-kd*omega
    require((effort*omega<=0).all(),'brake injecting power')
    row.update(trigger_ms=trigger,admissible=int(eligible),strict=passed,
               first_hold_ms=started*20,held_steps=len(indices),rebound_ms=rebound,
               identical_before_ms=started*20,control_sha256=sha(control),
               speed_mm_s=speed[29]*1000,remaining_m=left,stop_mm=row['stop_m']*1000,
               nearest_ms=620+int(gap.argmin())*20,
               deadline_mm_s=window(rates,2800)[0],clear_mm_s=window(rates,4800)[0],
               peak_after_stop_mm_s=float(speed[first//20-1:240].max()*1000),
               drift_x_mm_s=float(p[215:240,7].mean()*1000),
               ideal_aligned_mm_s=-terminal(row['slope_deg'],kd),
               drift_mm=float(np.linalg.norm(p[239,:2]-p[first//20-1,:2])*1000),
               sampled_abs_brake_Nm=float(np.abs(effort).max()),
               sampled_cross_brake_Nm=float(np.abs(effort[indices<240]).max()),
               sampled_over_60=int((abs(effort)>60).sum()))
    return row,replies,wheels,diagnostics


def pair(old,new):
    for k in ('layout','stage','terrain','cap_mm_s','trigger_ms','speed_mm_s','first_hold_ms','admissible'):
        require(old[k]==new[k],'unmatched '+k)
    p={k:new[k] for k in ('layout','stage','terrain','cap_mm_s','kd','trigger_ms','speed_mm_s','first_hold_ms','admissible')}
    p['change']=impact(new['admissible'],old['strict'],new['strict'])
    for k in ('strict','grade_pass','reason','stop_ms','stop_mm','rebound_ms','deadline_mm_s',
              'clear_mm_s','drift_x_mm_s','drift_mm','peak_after_stop_mm_s','sampled_abs_brake_Nm',
              'sampled_cross_brake_Nm','person_gap_m','accepted','actions','review_ms','review_mm_s',
              'max_accepted_mm','max_accepted_deg','max_tilt_deg','peak_dev_mm','min_gap_m','trace'):
        p['base_'+k]=old[k]
        p['new_'+k]=new[k]
    return p


def metrics(rows):
    test=[r for r in rows if r['admissible']]
    return dict(total=len(rows),eligible=len(test),passed=sum(r['strict'] for r in test),
        rejected={r['layout']+'_'+r['terrain']:r['reason'] if r['reason']!='measured' else 'late_stop'
                  for r in test if not r['strict']},
        lost_after_stop=sum(r['rebound_ms'] is not None for r in test),
        late_stop=sum(r['stop_ms']>2200 for r in test),complete=sum(r['complete'] for r in test),
        accepted=sum(r['accepted'] for r in test),scheduled=sum(r['actions'] for r in test),
        stop_ms=[min(r['stop_ms'] for r in test),max(r['stop_ms'] for r in test)],
        **{k:max(r[k] for r in test if r[k] is not None) for k in (
            'sampled_abs_brake_Nm','sampled_cross_brake_Nm','clear_mm_s','deadline_mm_s',
            'peak_after_stop_mm_s','stop_mm','drift_mm','peak_dev_mm','max_tilt_deg','load_max_N',
            'max_accepted_mm','max_accepted_deg')},
        **{k:min(r[k] for r in test) for k in ('min_gap_m','person_gap_m','min_normal_height_m')},
        mean_abs_drift_x_mm_s=float(np.mean([abs(r['drift_x_mm_s']) for r in test])))


def table(src,root):
    p=read(root/'plan.json')
    for k,h in p['scripts'].items():require(sha(ROOT/k)==h,'script changed '+k)
    _,_,caps,marks,maps=schedule(src)
    require(caps==p['caps'] and p['fixed']==marks and p['grid']==list(KD),'frozen inputs')
    scenes={s['id']:s for s in maps}
    frozen=root/'frozen.json'
    fit=read(frozen)
    check,extra=read(root/'check.json'),read(root/'extra.json')
    require(fit['plan']==sha(root/'plan.json') and check['frozen']==extra['frozen']==sha(frozen),'provenance')
    require(fit['stats']==aggregate(fit['fit']) and fit['selected']==select(fit['stats']),'unfrozen')
    selected=fit['selected']
    trials=fit['fit']+check['trials']+extra['trials']
    want={(stage,sid,terrain,kd,cap) for stage in ('fit','check','slow','mild')
          for sid in (list(scenes)[:2] if stage=='fit' else list(scenes)[2:])
          for terrain in (('up','down') if stage=='mild' else gc.TERRAINS)
          for kd in (KD if stage=='fit' else (5,selected)) for cap in [caps[terrain] if stage=='slow' else 200]}
    got={(e['stage'],e['id'],e['terrain'],e['kd'],e['cap']) for e in trials}
    require(got==want and len(got)==len(trials) and len(trials)==120,'condition coverage')
    records,receipts,contacts,events=[],[],[],[]
    for e in trials:
        require(e['mark']==marks[e['terrain']+'_'+e['id']],'wrong exposure')
        row,r,w,d=verify_one(src,root,scenes[e['id']],e)
        records.append(row);receipts.extend(r);contacts.extend(w);events.extend(d)
        print(row['stage'],row['layout'],row['case'],row['strict'],row['reason'],row['stop_ms'],
              row['rebound_ms'],row['review_ms'],flush=True)
    keys=lambda r:(r['stage'],r['terrain'],r['layout'])
    baseline={keys(r):r for r in records if r['kd']==5}
    pairs=[pair(baseline[keys(r)],r) for r in records if r['kd']!=5]
    stats={stage:{str(k):metrics([r for r in records if r['stage']==stage and r['kd']==k])
                  for k in (KD if stage=='fit' else (5,selected))} for stage in ('fit','check','slow','mild')}
    meta=dict(groups=stats,selected=selected,n=len(records),pairs=len(pairs),reproductions=len(baseline),
         frozen_sha256=sha(frozen),audit_sha256=sha(Path(__file__)),sim_s=round(sum(r['sim_s'] for r in records),2),
         **{k:sum(r[k] for r in records) for k in ('events','steps','actions','accepted','receipts','rejected',
         'false_accept','false_reject','complete','coverage','stable','sampled_over_60','admissible','strict')},
         min_gap_m=min(r['person_gap_m'] for r in records),
         collisions=sum(bool(r['collision']) for r in records),trip=sum(r['trip_ms'] is not None for r in records))
    return {'逐圈':records,'逐对':pairs,'逐回执':receipts,'逐轮接触':contacts,'触发诊断':events},meta


def run(src,root):
    tables,meta=table(src,root)
    for name,rows in tables.items():
        export(root/(name+'.csv'),rows)
    write(root/'汇总.json',meta)
    print({k:v for k,v in meta.items() if k!='groups'},flush=True)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
