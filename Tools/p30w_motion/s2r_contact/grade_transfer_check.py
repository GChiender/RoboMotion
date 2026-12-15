"""Independent reconstruction of a delay perturbation without changing the old trajectory checker."""
from pathlib import Path
from unittest.mock import patch
import sys,csv
import numpy as np
from s2r_recheck.grade_check import assess,export,EXTRA
from s2r_recheck.grade_cross_check import person
from .grade_transfer import SOURCE,FROZEN,PARAM,PLAN,gc,ROOT,sha,read,write,require,evidence
from .grade_audit import window,impact
from .grade_proof import dependencies

ARCHIVE='9e23bd3512029df827c1d6b5dd4824b1569730015219fec3e128b5ff200ac0a6'


def old_hold(mask):
    return np.r_[False,mask[:-1]]


def verify(root,e,s,lag=True):
    key,sid,terrain,kd=e['case'],e['id'],e['terrain'],e['kd']
    p=root/key/sid
    with patch.dict(EXTRA,{key:EXTRA[terrain]}):
        row,back,taps=assess(root,root,e,s,160)
    if lag:
        cfg=e['model']
        for field,val in zip(('gain','armature','damping','dry'),PARAM):
            require(cfg[field]==[val]*4,'parameter')
        require(cfg['delay_ticks']==[8]*4+[0]*8+[11]*4,'clock')
    zpath=p.with_suffix('.control.npz')
    require(sha(zpath)==e['files'][zpath.name],'control hash')
    with np.load(p.with_suffix('.npz')) as z,np.load(zpath) as c:
        q,cmd,mit,desired=z['plant'],z['command'],z['mit'],z['requested']
        hold=c['hold']
        evidence(cmd,c['native'],mit,hold,kd)
        rates=np.vstack([z['warm_rates'],np.column_stack([np.hypot(*q[:,7:9].T),abs(q[:,12])])])
    raw=read(p.with_suffix('.json'))
    events=raw['events']
    mark=e['mark']
    require(raw['result']['trigger_ms']==mark['at_ms']==600 and events[3]['requested']==0,'trigger')
    require([v['ms'] for v in events if v['truth']]==list(range(600,2800,200)),'exposure')
    require(not desired[30:140].any() and desired[:,0].max()<=.200000001,'requests')
    gap=np.linalg.norm(person(mark)-q[30:140,:2],axis=1)-.826
    require(abs(gap.min()-row['person_gap_m'])<1.e-10,'world path')
    task=raw['tasks'][0]
    speed=float(np.linalg.norm(q[29,7:9]))
    dist=float(np.linalg.norm(q[29,:2]-task[1]))
    gate=gc.gate(speed,dist,task[3])
    first=next(v['ms'] for v in events if v['ms']>=600 and v['stop'])
    require(row['stop_ms']==first-600,'first stop')
    again=next((v['ms'] for v in events if first<v['ms']<=4800 and not v['permit'] and not v['stop']),None)
    details=[]
    for v in events:
        t=v['ms']
        peak,spin,ok=window(rates,t)
        require(v['stop']==ok,'stop')
        if t<600:continue
        i=t//20
        if t>4800 and v['status']!='REVIEW' and not v['done'] and not (
                sid=='P39' and terrain=='up2' and 61000<=t<=64000):continue
        j=i-25+int(rates[80+i-25:80+i,0].argmax())
        details.append(dict(case=key,layout=sid,kd=kd,ms=t,requested=v['requested']+1,
            status=v['status'],stopped=int(ok),reason=v['reason'],peak_mm_s=peak,spin_rad_s=spin,
            peak_at_ms=20*(j+1),current_mm_s=rates[80+i-1,0]*1000,hold=int(hold[i-1]),
            peak_vx_mm_s=q[j,7]*1000,peak_vy_mm_s=q[j,8]*1000,
            wheel_rim_mm_s_max=np.max(np.abs(q[j,-4:]))*108))
    active=old_hold(hold) if lag else hold
    indices=np.flatnonzero(active)
    torque=np.abs(q[indices-1,-4:])*kd
    row.update(case=key,terrain=terrain,kd=kd,lag_ms_wheel=5.5 if lag else 0,
         admissible=int(gate),strict=int(gate and row['grade_pass']),speed_mm_s=speed*1000,remaining_m=dist,
         first_hold_ms=int(np.flatnonzero(hold)[0])*20,rebound_ms=again,
         deadline_mm_s=window(rates,2800)[0],clear_mm_s=window(rates,4800)[0],
         max_brake_Nm=float(torque.max()),max_initial_brake_Nm=float(torque[indices<240].max()),
         sampled_over_60=int((torque>60).sum()),control_sha256=sha(zpath),
         drift_x_mm_s=float(np.mean(q[215:240,7])*1000))
    for r in back+taps:r['case']=key
    return row,back,taps,details


def matched(a,b,pa,pb):
    for k in ('layout','terrain','admissible','speed_mm_s','first_hold_ms'):
        require(a[k]==b[k],'match '+k)
    j=a['first_hold_ms']//20
    with np.load(pa) as x,np.load(pb) as y:
        for k in ('plant','command','mit','requested'):
            np.testing.assert_array_equal(x[k][:j],y[k][:j])
        np.testing.assert_array_equal(x['warm_pose'],y['warm_pose'])
    with np.load(pa.with_suffix('.contact.npz')) as x,np.load(pb.with_suffix('.contact.npz')) as y:
        for k in ('load','mu','centers'):
            np.testing.assert_array_equal(x[k][:160+j],y[k][:160+j])
    out={k:b[k] for k in ('layout','terrain','admissible','speed_mm_s','first_hold_ms')}
    out['change']=impact(a['admissible'],a['strict'],b['strict'])
    for tag,row in [('base_',a),('new_',b)]:
        for k in ('kd','strict','reason','stop_ms','rebound_ms','clear_mm_s','max_brake_Nm','max_initial_brake_Nm',
               'review_ms','review_mm_s','accepted','max_accepted_mm','max_accepted_deg','person_gap_m','trace'):
            out[tag+k]=row[k]
    return out


def summary(items):
    good=[r for r in items if r['admissible']]
    return dict(n=len(items),eligible=len(good),passed=sum(r['strict'] for r in good),
        accepted=sum(r['accepted'] for r in good),scheduled=sum(r['actions'] for r in good),
        failed=[r['trace'] for r in good if not r['strict']],
        lost_after_stop=sum(r['rebound_ms'] is not None for r in good),
        worst_stop=max(r['stop_ms'] for r in good),
        min_gap_m=min(r['person_gap_m'] for r in good),
        **{k:max(r[k] for r in good) for k in ('max_brake_Nm','max_initial_brake_Nm','load_max_N',
            'max_tilt_deg','max_accepted_mm','max_accepted_deg','peak_dev_mm','clear_mm_s')})


def run(fit,base,root):
    require(sha(base/'SHA256SUMS')==ARCHIVE and sha(base/'frozen.json')==FROZEN,'prior')
    require(sha(fit)==SOURCE,'fit1')
    plan=read(root/'plan.json')
    for k,h in plan['scripts'].items():require(sha(ROOT/k)==h,'changed script')
    jobs=read(root/'runs.json')
    old=read(base/'check.json')['trials']
    scenes={s['id']:s for s in gc.unseen()[2:]}
    require(len(jobs)==len(old)==32,'coverage')
    rows=[];feedback=[];contact=[];diag=[];pairs=[]
    for e,ref in zip(jobs,old,strict=True):
        require(all(e[k]==ref[k] for k in ('case','id','terrain','kd','mark')),'changed case')
        r,f,c,d=verify(root,e,scenes[e['id']])
        rows.append(r);feedback.extend(f);contact.extend(c);diag.extend(d)
        print(r['case'],r['layout'],r['strict'],r['reason'],r['review_mm_s'],flush=True)
    for i,(a,b) in enumerate(zip(rows[:16],rows[16:],strict=True)):
        require(jobs[i]['model']==jobs[16+i]['model'],'different initial pose')
        pairs.append(matched(a,b,root/a['trace'],root/b['trace']))
    for name,items in [('逐圈',rows),('逐对',pairs),('逐回执',feedback),('逐轮接触',contact),('触发诊断',diag)]:
        export(root/(name+'.csv'),items)
    stats=dict(audit=sha(Path(__file__)),base=ARCHIVE,groups={str(k):summary([r for r in rows if r['kd']==k]) for k in (5,12)},
       **{k:sum(r[k] for r in rows) for k in ('events','steps','accepted','receipts','rejected','false_accept',
            'false_reject','coverage','stable','sampled_over_60')},collisions=sum(bool(r['collision']) for r in rows),
        trip=sum(r['trip_ms'] is not None for r in rows),slowest=min(r['speed_mm_s'] for r in rows),
        fastest=max(r['speed_mm_s'] for r in rows))
    write(root/'汇总.json',stats)
    print(stats,flush=True)
    deps=dependencies(base.parent,[PLAN,PLAN.with_name('test_transfer.py'),Path(__file__)])
    for p in (fit,base/'SHA256SUMS'):
        deps['full'][p.relative_to(Path.home()/'Workspace/RoboDog').as_posix()]=sha(p)
    write(root/'恢复清单.json',deps)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
