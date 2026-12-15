"""Independent 50 Hz physical-state and observation-consistency scoring."""
import sys,csv,math
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_rgb.catalog import distance
from s2r_recheck.grade_check import coverage,contact_values,plane,export,EXTRA
from s2r_recheck.grade_cross_check import person
from s2r_contact.grade_audit import evidence,read
from s2r_contact.grade_transfer import ROOT,gc,sha,write,require
from s2r_contact.grade_proof import dependencies
from .hold_run import PLAN,FAULTS,KEY,TRANSFER,ARCHIVE


def rolling(x):
    peak=np.full(len(x),np.inf)
    peak[24:]=np.lib.stride_tricks.sliding_window_view(x,25).max(1)
    return peak


def samples(q):
    v=rolling(np.hypot(q[:,7],q[:,8]))
    g=rolling(np.abs(q[:,12]))
    return ((v<=.01)&(g<=.05)),v,g


def permit(stopped,clear,i):
    return bool(i is not None and i>=100 and stopped[i-100:i+1].all() and clear[i-100:i+1].all())


def classify(accepted,pos,ang,stop,spoof):
    valid=bool(pos<=.08 and ang<=5 and stop)
    if spoof:return 'false_accept' if accepted else 'protocol_refused'
    if accepted:return 'valid' if valid else 'false_accept'
    return 'false_reject' if valid else 'correct_reject'


def onset(flags):
    return np.flatnonzero(flags&~np.r_[False,flags[:-1]])


def check_sensor(pack,mode):
    t=pack[:,0].astype(int)
    np.testing.assert_array_equal(t,np.arange(-3180,-3180+20*len(t),20))
    sp=np.hypot(*np.diff(pack[:,1:3],axis=0).T)*50
    p=rolling(np.r_[np.inf,sp])
    w=rolling(abs(pack[:,4]))
    fault_at={'missing':420,'stale':1820,'late_clear':4780,'occluded':8600}.get(mode)
    valid=(pack[:,16]==0)
    if fault_at:
        require(np.all(valid[t<fault_at]) and not valid[t>=fault_at].any(),'fault time or missing latch')
    np.testing.assert_array_equal(pack[valid,5],t[valid])
    np.testing.assert_array_equal(pack[valid,6],t[valid]-5)
    active=valid&(t>=-2600)
    np.testing.assert_allclose(pack[active,10],p[active],atol=1e-10,rtol=0)
    np.testing.assert_allclose(pack[active,11],w[active],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(pack[active,12],((p<=.01)&(w<=.05))[active])
    require(not pack[~valid,12].any(),'held stationary after observation fault')
    occ=((t>=600)&(t<2800))|((mode=='repeat_person')&(t>=4020)&(t<4220))
    visible=~(((t>=1200)&(t<1600))|((mode=='occluded')&(t>=2800)))
    np.testing.assert_array_equal(pack[:,7],occ&visible)
    np.testing.assert_array_equal(pack[:,8],visible)
    np.testing.assert_array_equal(pack[:,9],~occ&visible)


def one(job):
    root,group,entry,scene,mark=job
    path=root/group/entry['trace']
    log=path.with_suffix('.json')
    require(sha(path)==entry['arrays'] and sha(log)==entry['record'],'archive hash')
    d=read(log)
    with np.load(path) as z:arrays=dict(z)
    sid=d['layout'];model=d['model'];terrain=d['terrain'];kd=d['kd'];continuous=d['continuous'];mode=d['mode']
    key=dict(group=group,model=model,kd=kd,terrain=terrain,layout=sid,policy='hold' if continuous else 'once',mode=mode)
    trace=path.relative_to(root).as_posix()
    require(mark==d['reference'] and mark['at_ms']==600,'world path')
    require(all(np.isfinite(v).all() for k,v in arrays.items() if k not in ('axis','legs')),'numeric input')
    a=arrays
    pack=a['packet'];p=a['plant'];n=len(p)
    require(p.shape==(n,45) and pack.shape==(n+160,17) and a['warm'].shape==(160,13),'array dimensions')
    require(a['mit'].shape==(n,16,6) and len(set(a['axis']))==16,'full dynamics')
    require(a['effort'].shape==(160+n,3),'torque tracking')
    evidence(a['command'],a['native'],a['mit'],a['hold'],kd)
    np.testing.assert_allclose(a['elapsed'],np.arange(1,len(pack)+1)*.02,atol=1e-7,rtol=0)
    check_sensor(pack,mode)
    q=np.vstack([a['warm'],p[:,:13]])
    ok,vel,spin=[v[159:] for v in samples(q)]
    ob=pack[159:]
    if mode!='drift':np.testing.assert_allclose(ob[:,1:3],q[159:,:2],atol=.50001e-6,rtol=0)
    still=ob[:,12].astype(bool);clear=ob[:,9].astype(bool)
    require(not a['requested'][~clear[:-1]].any(),'movement during hazard')
    require(not a['requested'][ob[:-1,16].astype(bool)].any(),'movement after invalid observation')
    require(a['requested'][:,0].max()<=.200000001,'cap')
    ts=d['tasks'];events=d['events']
    require([v['ms'] for v in events]==list(range(0,n*20+1,200)),'event ticks')
    bad_start=[];revocations=[]
    release=d['resume_ms'];ri=release//20 if release else None
    uncertain=0
    for ev in events:
        j=ev['ms']//20
        require(ev['stop']==bool(still[j]),'outdated stop claim')
        if not ev['permit']:require(not a['requested'][j:j+10].any(),'unauthorized request')
        if ev['status']=='ACCEPTED' or 'RESUME' in ev['effects']:
            if not ok[j]:bad_start.append(j*20)
        if ev['status']=='REVIEW':
            require(not a['requested'][j:].any(),'review escaped')
            require('ALERT' in ev['effects'] and 'STOP' in ev['effects'],'missing effect')
    starts=onset(ob[:,16].astype(bool))
    invalid_ms=20*int(starts[0]) if len(starts) else None
    reviews=[ev for ev in events if ev['status']=='REVIEW']
    if reviews:require(all(e['status']=='REVIEW' for e in events[reviews[0]['ms']//200:]),'not latched')
    seen=[v for v in d['feedback']]
    require([v['index'] for v in seen]==list(range(len(seen))),'order')
    answers=[]
    for f in seen:
        j=f['ms']//20;i=f['index']
        v=p[j-1]
        goal=ts[i][1];h=ts[i][2]
        pos=math.dist(v[:2],goal)
        yaw=abs(math.degrees(math.remainder(gc.heading(v)-h,2*math.pi)))
        require(still[j] and events[j//10]['done'],'receipt without stop')
        np.testing.assert_allclose([f['pos'],f['ang'],f['velocity'],f['omega']],
            [math.dist(ob[j,1:3],goal),abs(math.degrees(math.remainder(h-ob[j,3],2*math.pi))),ob[j,10],ob[j,11]],
            atol=1.e-8,rtol=0)
        outcome=classify(f['accepted'],pos,yaw,ok[j],f.get('injected'))
        answers.append(dict(**key,index=i+1,ms=f['ms'],accepted=int(f['accepted']),verdict=outcome,
                        measured_mm=1000*f['pos'],true_mm=1000*pos,measured_deg=f['ang'],true_deg=yaw,
                        measured_peak_mm_s=1000*f['velocity'],true_peak_mm_s=1000*vel[j],true_peak_rad_s=spin[j],
                        injection=f.get('injected'),trace=trace))
    count=Counter(f['verdict'] for f in answers)
    # Contact, tilt, edge and route scoring, independently from the navigation packet.
    degree,band=EXTRA[terrain]
    normal,origin=plane(scene,degree)
    height=(p[:,:3]-origin)@normal
    tilt=np.degrees(np.arccos(np.clip(1.-2.*(p[:,4]**2+p[:,5]**2),-1.,1.)))
    mu=a['mu'][160:];load=a['load'][160:]
    contact_values(a['zone_x'][160:],mu,band)
    covered,mixed=coverage(mu,load,band)
    targets=np.array([scene['start']]+[task[1] for task in ts])
    idx=np.repeat([e['index'] for e in events],10)[:n]
    xy=q[159:-1,:2]
    dev=distance(xy,targets[idx],targets[idx+1])
    gaps=np.minimum(xy,np.array(scene['size'])-xy).min(1)
    for left,bot,right,top,_ in scene['boxes']:
        delta=np.maximum(0,np.maximum([left,bot]-xy,xy-[right,top]))
        gaps=np.minimum(gaps,np.linalg.norm(delta,axis=1))
    # Use the same 110-point world trajectory even for paired runs with slightly different locations.
    exposure=n>=140
    start=float(np.linalg.norm(p[29,7:9])) if n>=30 else None
    enough=exposure and gc.gate(start,np.linalg.norm(p[29,:2]-ts[0][1]),ts[0][3])
    gap=float((np.linalg.norm(p[30:140,:2]-person(mark),axis=1)-.826).min()) if exposure else None
    stop=next((j for j in range(30,len(ok),10) if ok[j]),None)
    end=ri if ri else n
    valid_release=permit(ok,clear,ri)
    sensed_release=permit(still,clear,ri)
    if continuous and ri:require(sensed_release,'continuous evidence violated')
    lost=0
    for source,state in [('pose_gyro',still),('truth',ok)]:
        for j in np.flatnonzero(state[:-1]&~state[1:])+1:
            if not 30<j<=end:continue
            if source=='truth':lost+=int(stop is not None and j>stop)
            revocations.append(dict(**key,source=source,ms=int(j*20),stop_sensor=int(still[j]),
              stop_true=int(ok[j]),measured_mm_s=1000*ob[j,10],true_mm_s=1000*vel[j],
              measured_spin=ob[j,11],true_spin=spin[j],release_ms=release,
              sensor_clear_start_ms=int(ob[j-1,14]) if ob[j-1,14]>=0 else None,trace=trace))
    mask=(np.arange(n+1)>=30)&(np.arange(n+1)<=end)
    true_reversal=bool(stop is not None and (~ok[stop:end+1]).any())
    passed=bool(d['reason']=='complete' and count['valid']==len(ts) and len(d['checks'])==3
        and all(c['predicted']==c['expected'] for c in d['checks']) and not bad_start
        and enough and gap>0 and stop is not None and stop<=140 and ri and ri>=240
        and covered and not d['contact_fault'] and tilt.max()<=45. and height.min()>=.25
        and gaps.min()>=.67 and dev.max()<=.12 and d['trip_ms'] is None)
    paused=[ev['ms'] for ev in events if ev['status']=='PAUSED']
    pause_exits=[ev['ms'] for ev in events if ev['operator']=='resume']
    metrics=dict(**key,reason=d['reason'],strict=int(passed),renewed=int(passed and valid_release),
        uninterrupted=int(passed and valid_release and not true_reversal),complete=int(events[-1]['complete']),
        admissible=int(enough),speed_mm_s=start*1000 if start else None,stop_ms=(stop-30)*20 if stop else None,
        measured_stop_ms=d['blocked_stop_ms']-600 if d['blocked_stop_ms'] else None,
        release_ms=release,continuous_true=int(valid_release),continuous_sensor=int(sensed_release),
        rebound=int(true_reversal),resets=len(d['resets']),truth_losses=lost,
        false_stop_ticks=int(np.sum(still&~ok&mask)),missed_stop_ticks=int(np.sum(~still&ok&mask)),
        unsafe_start=len(bad_start),first_unsafe_ms=bad_start[0] if bad_start else None,
        pause_ticks=len(paused),pauses=sum(ev['operator']=='pause' and (i==0 or events[i-1]['operator']!='pause')
            for i,ev in enumerate(events)),resumed_handoffs=len(pause_exits),first_pause_ms=min(paused,default=None),
        invalid_ms=invalid_ms,review_ms=reviews[0]['ms'] if reviews else None,review_reason=reviews[0]['reason'] if reviews else None,
        actions=len(ts),feedback=len(answers),accepted=sum(r['accepted'] for r in answers),
        valid=count['valid'],false_accept=count['false_accept'],false_reject=count['false_reject'],
        protocol_refused=count['protocol_refused'],check_count=len(d['checks']),
        max_accepted_mm=max((f['true_mm'] for f in answers if f['accepted']),default=None),
        max_accepted_deg=max((f['true_deg'] for f in answers if f['accepted']),default=None),
        steps=n,events=len(events),person_gap_m=gap,center_m=float(gaps.min()),max_dev_mm=float(dev.max()*1000),
        peak_tilt_deg=float(tilt.max()),min_height_m=float(height.min()),max_load_N=float(load.max()),
        coverage=int(covered),mixed=mixed,all_wheel_peak_Nm=float(a['effort'][160:,0].max()),
        brake_peak_Nm=float(a['effort'][160:,1].max()),clipped_steps=int(a['effort'][160:,2].sum()),
        path_limit=int(gaps.min()<.67 or dev.max()>.12),collision=int(d['reason']=='collision'),
        trace=trace,npz_sha=entry['arrays'],json_sha=entry['record'])
    return metrics,answers,revocations


def aggregate(items):
    total=('strict','renewed','uninterrupted','admissible','complete','rebound','resets',
        'false_stop_ticks','missed_stop_ticks','unsafe_start','pause_ticks','pauses','resumed_handoffs',
        'actions','accepted','feedback','false_accept','false_reject','protocol_refused','steps','events',
        'coverage','clipped_steps','path_limit','collision')
    peaks=('brake_peak_Nm','all_wheel_peak_Nm','max_load_N','peak_tilt_deg','max_dev_mm',
           'max_accepted_mm','max_accepted_deg','stop_ms','release_ms')
    return dict(n=len(items),**{k:sum(v[k] for v in items) for k in total},
          **{k:max((r[k] for r in items if r[k] is not None),default=None) for k in peaks},
          min_person_m=min((v['person_gap_m'] for v in items if v['person_gap_m'] is not None),default=None),
          center_m=min(v['center_m'] for v in items))


def compare(root,before,after):
    common=('group','model','terrain','layout','kd','push','push_ms','speed_mm_s','admissible')
    require(all(before[k]==after[k] for k in common),'comparison stimuli mismatch')
    push=after['push_ms']
    same_before=(push+100)//20 if push is not None else 240
    with np.load(root/before['trace']) as a,np.load(root/after['trace']) as b:
        for k in ['plant','command','mit','requested']:
            np.testing.assert_array_equal(a[k][:same_before],b[k][:same_before])
        for k in ['load','mu','effort','centers']:
            np.testing.assert_array_equal(a[k][:same_before+160],b[k][:same_before+160])
        same=int(np.array_equal(a['plant'],b['plant']))
    pair=dict(**{k:before[k] for k in common},prefix_ms=same_before*20,all_identical=same)
    for tag,row in (('old_',before),('new_',after)):
        for k in ('reason','strict','renewed','uninterrupted','rebound','resets','false_stop_ticks','unsafe_start',
             'release_ms','continuous_true','continuous_sensor','first_pause_ms','resumed_handoffs','pauses',
             'review_ms','accepted','false_accept','max_accepted_mm','brake_peak_Nm','trace'):
            pair[tag+k]=row[k]
    return pair


def audit(root,groups):
    head=read(root/'plan.json')
    for name,h in head['programs'].items():require(sha(ROOT/name)==h,'source changed')
    for name,h in [('制动辨识01',ARCHIVE),('制动外推01',TRANSFER),('双模型制动01',KEY)]:
        require(sha(root.parent/name/'SHA256SUMS')==h,'prior archive')
    scenes={s['id']:s for s in gc.unseen()[2:]}
    scores=[];answers=[];drops=[];pairs=[];rows=[];telemetry=[]
    jobs=[]
    for group in groups:
        batch=read(root/group/'runs.json')
        require(len(batch)=={'primary':64,'stress':32,'fault':16,'push':16}[group],'trial count')
        for entry in batch:
            path=root/group/entry['trace']
            doc=read(path.with_suffix('.json'))
            sid=doc['layout']
            jobs.append((root,group,entry,scenes[sid],head['marks'][doc['terrain']+'_'+sid]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for job,(r,replies,losses) in zip(jobs,pool.map(one,jobs),strict=True):
            _,group,e,_,_=job
            push=e.get('kind','')
            pulse=e.get('push_ms',[None])[0]
            if pulse is not None:
                require(e['push_ms']==list(range(pulse,pulse+100,20)),'wrong impulse')
                require(pulse==(3000 if push=='clearance' else e['receipt_ms']+20),'wrong impulse trigger')
            for row in [r,*replies,*losses]:
                row.update(push=push,push_ms=pulse)
            rows.append(r);answers.extend(replies);drops.extend(losses)
            print(group,r['model'],r['policy'],r['kd'],r['layout'],r['terrain'],r['reason'],
                 r['strict'],r['renewed'],r['rebound'],r['release_ms'],r['false_accept'],flush=True)
    for group in groups:
        if group=='fault':continue
        subset=sorted([r for r in rows if r['group']==group],key=lambda r:(r['model'],r['terrain'],r['layout'],r['kd'],r['push'],r['policy']=='hold'))
        for a,b in zip(subset[::2],subset[1::2],strict=True):
            require(a['policy']=='once' and b['policy']=='hold','paired order')
            pairs.append(compare(root,a,b))
    fields=['group','model','terrain','layout','kd','policy','mode','push']
    require(len({tuple(r[k] for k in fields) for r in rows})==len(rows),'duplicates')
    for r in rows:
        path=root/r['trace']
        doc=read(path.with_suffix('.json'))
        with np.load(path) as z:
            pack=z['packet'][159:]
            state=z['plant']
            ok,v,w=[x[159:] for x in samples(np.vstack([z['warm'],state[:,:13]]))]
        for item in doc['events']:
            t=item['ms'];j=t//20
            if t<=max(7000,r['release_ms'] or 0) or item['status'] in ('STEP_DONE','COMPLETED','REVIEW','PAUSED','ACCEPTED') or item['operator']:
                telemetry.append(dict(**{k:r[k] for k in fields},ms=t,index=item['requested']+1,
                      status=item['status'],reason=item['reason'],operator=item['operator'],local=item['local_fault'],
                      permit=int(item['permit']),visible=int(item['signal']['visible']),person=int(item['signal']['person']),
                      range_verified=int(item['signal']['clearance_confirmed']),
                      sensed=int(pack[j,12]),actual=int(ok[j]),sensor_peak_mm_s=pack[j,10]*1000,true_peak_mm_s=v[j]*1000,
                      sensor_spin=pack[j,11],actual_spin=w[j],clear_since=pack[j,14],release_ready=int(pack[j,15]),
                      trace=r['trace']))
    return rows,pairs,answers,drops,telemetry


def run(root):
    rows,pairs,answers,drops,timeline=audit(root,['primary','stress','push','fault'])
    fault=[r for r in rows if r['group']=='fault']
    out={}
    for group in ('primary','stress','clearance','handoff'):
        subset=[r for r in rows if r['group']==group or r['push']==group]
        out[group]={}
        for model in ('sr9','fit1','both'):
            out[group][model]={p:aggregate([r for r in subset if r['policy']==p and
               (r['model']==model or model=='both')]) for p in ('once','hold')}
    meta=dict(groups=out,totals=aggregate(rows),fault=aggregate(fault),pairs=len(pairs),
          program=sha(Path(__file__)),plan=sha(root/'plan.json'),push=sha(root/'push/plan.json'))
    for name,table in [('逐圈',rows),('逐对',pairs),('逐回执',answers),('撤销事件',drops),
                       ('故障注入',fault),('关键时刻',timeline)]:
        export(root/(name+'.csv'),table)
    write(root/'汇总.json',meta)
    print(meta['totals'],flush=True)
    files=[PLAN,*PLAN.parent.glob('*.py'),*Path(__file__).parent.glob('hold*.py'),PLAN.with_name('push.md')]
    inputs=dependencies(root.parent,files)
    full=Path.home()/'Workspace/RoboDog'
    prior=[root.parent/n/'SHA256SUMS' for n in ('制动辨识01','制动外推01','双模型制动01')]
    prior.append(root.parent.parent/'原厂策略闭环/轮轴响应01/轮轴辨识/frozen.json')
    for p in [*prior,*[full/'Tools/patrol_agent'/(f+'.py') for f in ('engine','interlocks','router','protocol')]]:
        inputs['full'][p.relative_to(full).as_posix()]=sha(p)
    write(root/'恢复清单.json',inputs)


if __name__=='__main__':run(Path(sys.argv[1]))
