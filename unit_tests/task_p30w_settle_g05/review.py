"""Recompute P30W simulation evidence. Cannot collect data, train or authorize a release."""
import json
from hashlib import sha256
from itertools import product
import math
import re
import numpy as np
from measure import ROOT, rows, schedule
from readiness import BASE, check, finite, zeros, inventory
from settle import ROOM

RUNS=BASE/'decision_runs'
FIR=BASE/'raw_fir'
SPIN_KEY="mode mu r n m"
RAW_KEY="shape mu r n pause m"
SAME_KEY="style mu r n g m"

def key(r,names):
    return tuple(r[k] for k in names.split())

def select(data,names,expected):
    ids=[tuple(map(str,k)) for k in expected]
    check(len(ids)==len(set(ids))==len(data),('test count',names,len(ids),len(data)))
    found={key(r,names):r for r in data}
    check(set(ids)==set(found),('missing, duplicated or unexpected data',names,list(set(ids)^set(found))[:2]))
    return found

def close(a,b,label):
    check(np.allclose(a,b,rtol=0,atol=2e-10,equal_nan=False),label)

def fingerprint(code):
    check(re.fullmatch('[a-f0-9]{64}',code) and len(set(code))>1,'missing motion fingerprint')

def load_trace(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)

def compare(r,**values):
    for name,value in values.items():
        close(float(r[name]),value,name)

def check_case(r):
    check(r['status']=='released' and not r.get('hit') and r.get('issue','0')=='0','release or contact')
    zeros(r,'pre wheel clips cycle_psi_ms cycle_over_ms')
    check(r['quiet500']=='1' and r.get('short_quiet','1')=='1','not settled')
    check(max(map(abs,finite(r,'cycle_psi_dot cycle_wz')))<=1.3,'body overspeed')
    end,drift,delay,dist=finite(r,'error drift_after_1500_deg active_s max_xy')
    check(delay>0 and dist>=0,'duration or drift')
    close(float(r.get('short_error',end-drift)),end-drift,'short window')
    check(max(abs(end),abs(end-drift))<=2,'recoil or target error')
    visible={'fast_prediction':0,'fast_demand':0,'short_v':0,'short_om':0,**r}
    a,b,x,y,v,om=finite(visible,'allocated fast_prediction demand fast_demand short_v short_om')
    check(min(a,b,x,y)>=0 and max(a,b)<=ROOM+1e-9,'allocation margin')
    check(0<=v<.03 and 0<=om<.06,'short motion')
    check(min(finite(r,'cycle_rl_n cycle_rl_20n cycle_all_n'))>=0,'negative force')
    for name in ('torque_peak','pre_wheel_peak'):
        if name in r:check(0<=float(r[name])<15,'wheel reference')
    fingerprint(r['mit_hash'])
    if r.get('mode')=='both':
        check(abs(float(r['first_deg'])-float(r['first_request_deg']))<=2,'waypoint error')
    if r.get('style')=='waypoint':
        check(abs(float(r['first_error']))<=2,'same direction waypoint')
    if 'mode' in r:
        check(float(r['max_last_v'])<.03 and float(r['max_last_omega'])<.06,'late motion')
        close(float(r['target_deg']),math.degrees(-float(r['r'])*.02*int(r['m'])),'target')
        close(float(r['end_deg'])-float(r['target_deg']),end,'target delta')
    else:
        close(float(r['target']),math.degrees(float(r['r'])*.02*int(r['m'])),'same direction sign')
        close(float(r['off_deg'])+float(r['post'])-float(r['target']),end,'same direction delta')

def check_raw(r,base=None,expected='RawTurn'):
    check(r['controller']==expected and r['status']=='ok' and r['quiet500']=='1' and not r['hits'],'raw trace status')
    zeros(r,'clips pre wheel ref_change')
    check(max(finite(r,'pre_peak final_peak'))<15,'pressure guard')
    check(min(finite(r,'peak_xy cycle_path_m cycle_xy_m rl_n rl_20n cycle_rl_n cycle_rl_20n cycle_rl_ns longest flight'))>=0,'pressure readings')
    v=max(finite(r,'cycle_wz cycle_psi_dot'))
    check(int(r['exceeds_rate'])==int(v>1.3),'pressure rate')
    sigs='cmd_sha ref_sha accepted_sha gain_sha'
    for name in sigs.split():fingerprint(r[name])
    check(r['cmd_sha']==r['ref_sha'],'altered reference')
    if base is not None:
        check(key(r,RAW_KEY)==key(base,RAW_KEY) and key(r,sigs)==key(base,sigs),'unmatched pressure comparison')
        zeros(base,'ref_change')
    a,b,_=schedule(r['shape'],float(r['r']),int(r['n']),int(r['pause']),1,int(r['m']))
    check(sha256(np.r_[a,b].tobytes()).hexdigest()==r['cmd_sha'],'wrong input sequence')
    close(float(r['target']),np.degrees(sum(b)*.02),'raw target')
    finite(r,'error')

def packet(r,d):
    """Check recorded data against independent kinematics and rolling sums."""
    j=int(d['start'])
    z,ref,a=(d[n]for n in ['request','reference','accepted'])
    count=len(z)
    for k,sz in [('body',(count*40,10)),('normal',(count*40,4)),('mit',(count,16,6)),('clips',(count,16)),('pre',(count,4)),('gyro',(count,3)),('down',(count,3)),('pos',(count,3)),('request',(count,)),('reference',(count,)),('accepted',(count,)),('yaw',(count,))]:
        check(d[k].shape==sz and np.isfinite(d[k]).all(),('coverage',k))
    check(0<j<count-25 and np.all(d['normal']>=0),'invalid trace')
    check(sha256(z.tobytes()).hexdigest()==r['cmd_sha'],'request digest')
    prev=np.r_[0.,a[:-1]]
    close(a,prev+np.clip(ref-prev,-.1,.1),'accepted slew')
    phys=d['body']
    v,om,q=phys[:,:3],phys[:,3:6],phys[:,6:]
    close((q*q).sum(axis=1),1.,'orientation norm')
    w,x,y,s=q.T
    heading=np.arctan2(2*(w*s+x*y),1-2*(y*y+s*s))
    close(np.exp(1j*heading[39:-1:40]),np.exp(1j*d['yaw'][1:]),'heading from quaternion')
    close(om[29:-11:40],d['gyro'][1:],'5 ms gyro')
    nz=1-2*(x*x+y*y)
    ny=2*(y*s+w*x)
    down=-np.column_stack((2*(x*s-w*y),ny,nz))
    close(down[29:-11:40],d['down'][1:],'5 ms gravity')
    roll=np.arctan2(ny,nz)
    pitch=np.arcsin(np.clip(down[:,0],-1,1))
    # ZYX rate derived from body rates, including pitch and roll.
    psi=(np.sin(roll)*om[:,1]+np.cos(roll)*om[:,2])/np.cos(pitch)
    for prefix,index in [('cycle_',0),('',40*j)]:
        force=d['normal'][index:,2]
        integ=np.cumsum(np.r_[0.,force])
        avg=(integ[40:]-integ[:-40])/40
        high=abs(om[index:,2])
        euler=abs(psi[index:])
        stats=dict(wz=high.max(),psi_dot=euler.max(),over_ms=(high>1.3).sum()*.5,psi_ms=(euler>1.3).sum()*.5,
              all_n=d['normal'][index:].max(),rl_n=max(force),rl_ns=force.sum()*.0005,rl_ms=force.argmax()*.5,rl_early=force[:960].max(),rl_mean=force.mean())
        compare(r,**{prefix+k:v for k,v in stats.items()})
        check(abs(float(r[prefix+'rl_20n'])-avg.max())<2e-8,'moving average')
    def quiet(t):
        return int(np.max(np.linalg.norm(v[40*(t-25):40*t],axis=1))<.03 and np.max(np.linalg.norm(om[40*(t-25):40*t],axis=1))<.06)
    y=np.degrees(np.unwrap(d['yaw']))
    end=np.median(y[-25:])-y[j]
    peak_xy=np.linalg.norm(d['pos'][j:,:2]-d['pos'][j,:2],axis=1).max()
    peak=abs(d['mit'][:,12:,1])
    pre=abs(d['pre'])
    compare(r,clips=d['clips'].sum(),wheel=(peak>=15).sum(),pre=(pre>=15).sum(),pre_peak=pre.max(),quiet500=quiet(count))
    if 'target' in d:
        off=int(d['off'])
        check(count-off==200 and np.all(z[off:]==0) and z[j-1]==0 and np.all(z[:j-1]==float(r['r'])),'release')
        check(np.all(z[j:off]*float(r['r'])<0),'opposite sign')
        goal=np.degrees(float(d['target']))
        compare(r,first_s=(j-1)*.02,active_s=(off-j)*.02,first_deg=y[j-1]-y[0],target_deg=goal,end_deg=end,error=end-goal,
           max_xy=peak_xy,short_quiet=quiet(off+75),short_error=np.median(y[off+50:off+75])-y[j]-goal,
           release_deg=y[off]-y[j],deadline_deg=y[j+int(r['m'])]-y[j],wheel_peak=peak.max())
    else:
        check(np.array_equal(z,ref),'raw reference')
        for k,b in [('ref_sha',ref),('accepted_sha',a),('gain_sha',d['mit'][:,:,3:])]:
            check(sha256(b.tobytes()).hexdigest()==r[k],k)
        compare(r,target=np.degrees(.02*z[j:].sum()),error=end-float(r['target']),peak_xy=peak_xy,final_peak=peak.max())
        pos=d['pos'][:,:2]
        first=d['normal'][:40*j,2]
        after=d['normal'][40*j:,2]
        k=int(after.argmax())
        loaded=np.flatnonzero(after[:k]>0)
        flight=.5*(k-int(loaded[-1]+1) if loaded.size else k)
        # Longest unsupported interval, including both boundary runs.
        grounded=np.flatnonzero(after>0)
        longest=.5*max(np.diff(np.r_[-1,grounded,len(after)])-1)
        compare(r,first_rl_ns=first.sum()*.0005, first_rl_n=first.max(), restart_480_ns=after[:960].sum()*.0005,
              cycle_xy_m=np.linalg.norm(pos-pos[0],axis=1).max(),end_xy_m=np.linalg.norm(pos[-1]-pos[j]),
              cycle_path_m=np.linalg.norm(np.diff(pos,axis=0),axis=1).sum(),flight=flight,longest=longest)

def compare_dump(disk,expected):
    check(len(disk)==len(expected),'case count')
    for actual,want in zip(disk,expected,strict=True):
        check(set(actual)==set(want),'different fields')
        for k,v in want.items():
            if isinstance(v,str):
                check(actual[k]==v,k)
            else:close(float(actual[k]),v,k)

def report_preflight():
    from contact_readout import tabulate, summarize, CHANNELS
    from direction_score import statistics
    f=BASE/'preflight'
    result=inventory()
    check(json.loads(json.dumps(result))==json.loads((f/'review.json').read_text()),'preflight changed')
    directions,across=statistics(f)
    compare_dump(rows(f/'directions.csv'),directions)
    compare_dump(rows(f/'across_mu.csv'),across)
    ids={r['case'] for r in across if r['same_sign_improves_all']}
    q=rows(f/'mid.csv')
    nominal={a['case']:a for a in q if a['mu']=='0.7'}
    ff=rows(f/'forward.csv')
    select(ff,'case',[(i,)for i in range(200)])
    for v in ff:
        old=nominal[v['case']]
        check(v['sha']==old['trace_sha'] and v['group']==old['block'],'forward mismatch')
        fingerprint(v['observation_sha'])
        compare(v,cost=float(old['total']),discounted=float(old['discounted_return']))
        check(abs(float(v['return_delta']))<1e-12,'return check')
    forward=json.loads((f/'forward.json').read_text())
    check(forward['profiles']==200 and forward['input_shape']==[200,18,271] and forward['output_shape']==[200,18,16],'forward dimensions')
    check(forward['deterministic_refused'] and not any(forward[k] for k in ['actions','value_nonzero','optimizer','updates','samples']),'forward training leakage')
    check(max(forward['largest_return_difference'],forward['largest_gae_difference'])<1e-12,'GAE')
    path=BASE/'contact'
    prof=rows(path/'profiles.csv')
    for p,b in zip(prof,q,strict=True):
        check(key(p,'case mu sha')==key(b,'case mu trace_sha'),'unpaired contact trace')
    values=load_trace(path/'witness.npz')
    base=values['values']
    check(base.shape==(600,111,14)and list(values['fields'])==CHANNELS,'contact shape')
    compare_dump(rows(path/'summary.csv'),tabulate(prof,base))
    sensors=load_trace(path/'lag.npz')
    observer=sensors['observer']
    check(sensors['samples'].shape==(600,111,38) and np.all(np.isfinite(sensors['samples'])) and observer.shape==(600,111,3,6),'lag shape')
    close(observer[:,:,0,:],base[:,:,[0,1,2,3,8,9]],'baseline observer changed')
    lag=[];summary={}
    for k,name in enumerate(('original','joint_time','current')):
        x=base.copy()
        x[:,:,:4]=observer[:,:,k,:4]
        x[:,:,8:10]=observer[:,:,k,4:]
        summary[name]=summarize(x[:,18:36].reshape(-1,14))
        lag.extend(dict(mode=name,**r) for r in tabulate(prof,x))
    compare_dump(rows(path/'lag.csv'),lag)
    picks=observer[:,18:36,1:,:4].reshape(-1,2,4)
    loads=base[:,18:36,4:8].reshape(-1,4)
    agree=np.all(picks[:,0]==picks[:,1],axis=-1)
    hit=(picks[:,0].astype(bool)&(loads>0))
    most=(hit&(loads==loads.max(axis=-1,keepdims=True))).any(axis=-1)
    check(hit.any(axis=-1)[agree].all(),'agreement on unsupported wheel')
    return dict(allow_training=result['allow_training'],updates=result['updates'],ppo_samples=result['ppo_samples'],
        cross_mu_profiles=len(ids),common_sign_combinations=sum(r['same_sign_improves_all'] for r in across),
        physical_identity_pairs=len(prof),signed_zero_pairs=sum(int(v['obs_signed_zero'])>0 for v in prof),
        signed_zero_values={k:sum(int(v[k])for v in prof) for k in ('obs_signed_zero','seq_signed_zero')},
        forward=forward,agreement_most_loaded=int(most[agree].sum()),disagreement_ticks=int((~agree).sum()),contact=summary)

def peak(a,k):
    return max(abs(float(r[k])) for r in a)

def spin_stats(a):
    vals=list(a)
    who=max(vals,key=lambda r:abs(float(r['error'])))
    wp=[r for r in vals if r.get('style')=='waypoint' or r.get('mode')=='both']
    return dict(count=len(vals),
        maximum_1500_deg=max(abs(float(r['error'])-float(r['drift_after_1500_deg'])) for r in vals),
        maximum_end_deg=peak(vals,'error'), mean_abs_end_deg=math.fsum(abs(float(r['error'])) for r in vals)/len(vals),
        worst_end_id=key(who,SAME_KEY if 'style' in who else SPIN_KEY),
        max_first_waypoint_deg=max([abs(float(r['first_error'])) if 'style' in r else abs(float(r['first_deg'])-float(r['first_request_deg'])) for r in wp], default=None),
        maximum_change_deg=peak(vals,'drift_after_1500_deg'),body_rad_s=peak(vals,'cycle_wz'),heading_rad_s=peak(vals,'cycle_psi_dot'),
        rl_n=peak(vals,'cycle_rl_n'),rl20_n=peak(vals,'cycle_rl_20n'),all_n=peak(vals,'cycle_all_n'),
        max_motion_m=peak(vals,'max_xy'),peak_wheel_demand=peak(vals,'demand'),peak_allocated=peak(vals,'allocated'),
        projected_profiles=sum(int(r['budget_projection'])>0 for r in vals),zero_ticks=int(who['zero_ticks']))

def join_verified(master,new):
    for k,item in new.items():
        if k in master:
            old=master[k]
            check(key(old,'mit_hash error short_error')==key(item,'mit_hash error short_error'),'inconsistent repeat')
        else:
            master[k]=item

def report_spin():
    from time_band import scenarios
    from same_plan import cases
    from evaluate_settled import group
    outcome={}
    registry={}
    dev=ROOT/'balanced'
    def evaluate(label,dest,ks,names=SPIN_KEY,tail=200):
        nonlocal outcome
        data=rows(dest)
        selected=select(data,names,ks)
        for r in data:
            check(int(r['zero_ticks'])==tail,'wrong observation period')
            check_case(r)
        outcome[label]=spin_stats(data)
        return selected

    for name in ('sweep','add','extra','phase','joints','check','waypoints','short'):
        k=evaluate(name,dev/(name+'.csv'),scenarios(name))
        join_verified(registry,k)
    outcome['unique_development']=spin_stats(registry.values())
    regr=evaluate('independent_legacy',dev/'independent.csv',scenarios('independent'))
    failed=rows(BASE/'challenge/independent.csv')
    select(failed,SPIN_KEY,scenarios('independent'))
    outcome['predecessor_clips']=sum(int(r['clips'])>0 for r in failed)
    blind=evaluate('independent_new',BASE/'blind/new.csv',scenarios('new'))
    check(not(set(blind)&(set(registry)|set(regr))) and len(blind)==720,'non-independent spin keys')
    join_verified(registry,regr); join_verified(registry,blind)
    outcome['unique_reverse']=spin_stats(registry.values())
    outcome['unique_reverse']['pre_wheel_peak']=peak(registry.values(),'pre_wheel_peak')
    outcome['unique_reverse']['final_wheel_peak']=peak(registry.values(),'torque_peak')
    outcome['unique_reverse']['fast_projections']=sum(int(r['fast_projections']) for r in registry.values())
    outcome['unique_reverse']['fast_demand']=peak(registry.values(),'fast_demand')
    outcome['unique_reverse']['fast_prediction']=peak(registry.values(),'fast_prediction')
    same={}
    for name in ('all','phase'):
        k=evaluate('same_'+name,dev/('same_'+name+'.csv'),cases(name),SAME_KEY)
        join_verified(same,k)
    join_verified(same,evaluate('extra_same',RUNS/'extra_same.csv',group('extra_same'),SAME_KEY))
    outcome['unique_same']=spin_stats(same.values())
    evaluate('extended',RUNS/'extended.csv',group('extended'),tail=500)
    sites=evaluate('sites',RUNS/'sites.csv',group('sites'),SPIN_KEY+' site')
    clearance=min(float(r['clearance_m'])for r in sites.values())
    check(clearance>0,'room contact')
    outcome['min_clearance_m']=clearance
    snapshot=select(rows(RUNS/'compare.csv'),SPIN_KEY,group('compare'))
    for k,r in snapshot.items():
        check(r['record']=='_'.join(k)+'.npz','duplicate path')
        packet(r,load_trace(RUNS/r['record']))
        if r['mode'] in ('angle','both'):
            check(r['status']=='released' and r['quiet500']==r['short_quiet']=='1' and max(map(abs,finite(r,'error short_error')))<=2 and max(finite(r,'cycle_wz cycle_psi_dot'))<=1.3,'paired trajectory')
            zeros(r,'clips wheel pre')
    outcome['trace_count']=len(snapshot)
    return outcome

def raw_stats(a):
    k=list(a)
    metrics='cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n cycle_all_n rl_n rl_20n error peak_xy end_xy_m longest'.split()
    return dict(count=len(k),over_rate=sum(int(r['exceeds_rate']) for r in k),
        max_abs={n:peak(k,n) for n in metrics},
        mean_abs={n:math.fsum(abs(float(r[n])) for r in k)/len(k) for n in metrics},
        clips=sum(bool(int(r['clips']))for r in k),wheel=sum(bool(int(r['wheel']))for r in k),
        pre=sum(bool(int(r['pre']))for r in k),quiet=sum(int(r['quiet500'])for r in k))

def raw_compare(prior,after):
    result={}
    for shape in ('step','smooth','all'):
        wanted=[k for k in prior if k[0]==shape or shape=='all']
        original=raw_stats(prior[t]for t in wanted)
        new=raw_stats(after[t]for t in wanted)
        changes={}
        for name in original['max_abs']:
            d=[abs(float(after[t][name]))-abs(float(prior[t][name]))for t in wanted]
            changes[name]=dict(lower=sum(x< -1e-7 for x in d),higher=sum(x>1e-7 for x in d))
        result[shape]=dict(before=original,after=new,changes=changes)
    return result

def pressure_data(root=None,controller='Firm'):
    from pressure_grid import inputs
    register={}
    for name in ('seam','focus','overview','early','left','high','nominal','low'):
        src=root or (FIR if name in ('seam','focus','overview') else BASE/'pressure')
        rr=rows(src/(name+'.csv'))
        for r in rr:
            check(r['group']==name,'unknown pressure label')
        plan=[(*k[:5],k[-1]) for k in inputs(name)]
        data=select(rr,RAW_KEY,plan)
        if name=='seam':
            prior=select(rows(FIR/'prior.csv'),RAW_KEY,plan)
            check(prior==select(rows(BASE/'pressure/prior.csv'),RAW_KEY,plan),'baseline changed')
        for k,r in data.items():
            check_raw(r,prior.get(k),controller if root else 'RawTurn')
            if k in register:
                a=register[k]
                check(all(a[x]==r[x] for x in a if x!='group'),'raw repeat changed')
            if name=='overview':
                packet(r,load_trace(src/('_'.join(k[:5])+'.npz')))
        register.update(data)
    check(len(register)==3519,'unique pressure count')
    return prior,register

def pressure_report(root=None,controller='Firm'):
    prior,register=pressure_data(root,controller)
    after=raw_stats(register.values())
    Q=('step','0.9','-1.3','150','2','150')
    keys='error peak_xy end_xy_m flight longest cycle_wz cycle_psi_dot cycle_rl_n cycle_rl_20n cycle_all_n rl_n rl_20n rl_early rl_ms restart_480_ns cycle_rl_ns cycle_xy_m cycle_path_m pre_peak final_peak'
    focus=[dict(zip(keys.split(),finite(a[Q],keys),strict=True)) for a in (prior,register)]
    for k in ('cycle_rl_n','cycle_rl_20n','rl_n','rl_20n','peak_xy','flight','longest'):
        check(focus[1][k]<focus[0][k],('critical load or drift',k))
    return dict(all=after,matched=raw_compare(prior,register),critical=focus)

def probe_report():
    from release_pairs import validate
    pairs=validate(rows(BASE/'release_pairs.csv'))
    data={}
    for x in pairs:
        a,b,c=finite(x,'rolling_nms side_nms yaw_nms')
        close(a+b,c,'impulse decomposition')
        if x['case']=='rebound':
            data[x['input_history']+'_'+x['feedback']]={k:float(x[k])for k in 'release_s initial_hip_rad release_error change_480_deg change_1500_deg error_1500_deg error_4000_deg tangential_side_m_s yaw_nms rolling_nms side_nms clips pre'.split()}
    for path in (ROOT/'reference',BASE/'feedback'):
        for r in rows(path/'cases.csv'):
            p=path/(r['name']+'.npz')
            d=load_trace(p)
            start=int(d['tap_start'])*40
            raw=d['forces']
            close(raw[:,:,2],d['normal'][start:start+len(raw)],'contact force at substep')
            close(raw[:,:,3],raw[:,:,4]+raw[:,:,5],'angular momentum')
            if path==BASE/'feedback':
                name={'rebound':'angle_0.9_1.3_150_175','near':'angle_0.9_1.3_150_75','mirror':'angle_0.9_-1.3_150_175','room':'both_0.5_-1.3_161_50','direct':'step_0.9_-1.3_150_2'}[r['name']]
                other=load_trace(({'direct':FIR,'mirror':BASE/'repeat'}.get(r['name'],RUNS))/(name+'.npz'))
                for k in 'request accepted reference pos yaw gyro down body mit pre normal clips'.split():
                    check(np.array_equal(d[k],other[k][:len(d[k])]),('different diagnostics',name,k))
    return dict(crossed_inputs=len(pairs),traced_feedback=10,rebound=data)

def delay_stats():
    from delay_check import CONDITIONS,delays,spin_cases
    endpoints=rows(BASE/'preflight/mid.csv')
    priors={key(r,'case mu'):r for r in endpoints}
    spin_baseline=rows(BASE/'delays/spin_nominal.csv')
    prior_spin={key(r,SPIN_KEY):r for r in spin_baseline}
    values={}
    for label in CONDITIONS:
        mid=rows(BASE/f'delays/mid_{label}.csv')
        spin=rows(BASE/f'delays/spin_{label}.csv')
        select(mid,'case mu',priors)
        select(spin,SPIN_KEY,spin_cases())
        ok=[]
        for r in mid:
            b=priors[key(r,'case mu')]
            check(r['label']==label and key(r,'raw_sha block history rate n gap')==key(b,'raw_sha block history rate n gap'),'delay stream')
            if r['status'] not in ('ok','limit_or_motion'):
                check(r['issue']=='1','unreported error')
                continue
            fingerprint(r['physical_sha'])
            paired=b['physical_sha']==r['physical_sha']
            check(paired==bool(int(r['taps_equal'])),'missing identity')
            check(b['steps']==r['control_steps'],'truncated time')
            compare(r,base_deg=float(b['error_deg']),delta_deg=float(r['angle_deg'])-float(b['error_deg']))
            failed=any(finite(r,'pre wheel clips')) or r['quiet']!='1' or float(r['peak_rate'])>1.3
            check((r['status']!='ok')==failed==bool(int(r['issue'])),'timing result')
            if label=='nominal':check(paired and float(r['delta_deg'])==0.,'baseline different')
            ok.append(r)
        sp=[]
        for r in spin:
            check(r['label']==label,'variant')
            if r['status']!='released':
                check(r['issue']=='1','missed timeout')
                continue
            z=prior_spin[key(r,SPIN_KEY)]
            check(float(r['target_deg'])==float(z['target_deg']),'spin target')
            reason=any(finite(r,'pre wheel clips')) or r['quiet500']!='1' or r['short_quiet']!='1' or max(finite(r,'cycle_wz cycle_psi_dot'))>1.3 or max(map(abs,finite(r,'error short_error')))>2
            check(reason==bool(int(r['issue'])),'spin classification')
            sp.append(r)
        by={}
        for mu in ('0.5','0.7','0.9','all'):
            part=[r for r in ok if r['mu']==mu or mu=='all']
            total=600 if mu=='all'else 200
            delta=np.array([abs(float(r['delta_deg']))for r in part])
            err=np.array([abs(float(r['angle_deg']))for r in part])
            by[mu]=dict(attempts=total,complete=len(part),flags=total-sum(r['issue']=='0'for r in part),
                mean_abs_change=float(delta.mean()) if len(delta)else None,
                median_change=float(np.median(delta))if len(delta)else None,
                p95_change=float(np.quantile(delta,.95))if len(delta)else None,
                max_change=max(delta,default=None),mean_abs=float(err.mean())if len(err)else None,
                worst=max(err,default=None),over_two=int((err>2).sum()),
                sign_changed=sum(float(r['angle_deg'])*float(r['base_deg'])<0 for r in part),
                above_one=sum(1 for r in part if abs(float(r['delta_deg']))>1.),
                clips=sum(int(r['clips'])>0 for r in part))
        s=dict(attempts=len(spin),complete=len(sp),flags=sum(int(r['issue'])for r in spin),
            peak_deg=peak(sp,'error')if sp else None,peak_deg_1500=peak(sp,'short_error')if sp else None,
            rate=max((max(finite(r,'cycle_wz cycle_psi_dot')) for r in sp),default=None),
            clips=sum(int(r['clips'])>0 for r in sp),touches=sum(int(r['wheel'])+int(r['pre'])>0 for r in sp),
            rate_violations=sum(max(finite(r,'cycle_wz cycle_psi_dot'))>1.3 for r in sp),
            angle_violations=sum(max(map(abs,finite(r,'error short_error')))>2 for r in sp),
            motion=sum(r['quiet500']!='1' or r['short_quiet']!='1' for r in sp))
        values[label]=dict(actuator_ms=delays(label)[::4].tolist(),mid=by,spin=s)
    return values

def repeat_stats():
    from evaluate_settled import group
    from pressure_grid import inputs
    registry=rows(BASE/'repeat/repeat.csv')
    names={RUNS/('_'.join(map(str,k))+'.npz')for k in group('samples')}
    names.update(FIR/('_'.join(map(str,k[:5]))+'.npz')for k in inputs('overview'))
    by=select(registry,'name',[(f.name,)for f in names])
    for p in names:
        r=by[(p.name,)]
        d=load_trace(p)
        h=sha256()
        for k in sorted(d):
            h.update(k.encode());h.update(d[k].tobytes())
        check(r['digest']==h.hexdigest(),'failed repeat')
        compare(r,channels=len(d),ticks=len(d['request']),physical_steps=len(d['body']))
    opposite,=rows(BASE/'repeat/mirror.csv')
    packet(opposite,load_trace(BASE/'repeat'/opposite['record']))
    return dict(exact_episodes=len(registry),physics_steps=sum(int(r['physical_steps'])for r in registry),additional_mirror=1)

def load_stats(d):
    j=int(d['start'])*40
    f=d['normal'];z=f[:,2]
    early=f[j:j+960]
    r=early[:,2]
    def moving(q):return float(np.convolve(q,np.ones(40)*.025,'valid').max())
    m=[moving(q)for q in f.T]
    return dict(left_rear_peak=z.max(),left_rear_20ms=moving(z),early_peak=r.max(),early_20ms=moving(r),
        early_ns=r.sum()*.0005,early_time_ms=float(r.argmax()*.5),early_all=early.max(),early_all_20ms=max(moving(q)for q in early.T),
        all_peak=f.max(),all_20ms=max(m),wheel_peaks=f.max(axis=0).tolist(),wheel_means_20ms=m,
        restart_peak=z[j:].max(),restart_20ms=moving(z[j:]),cycle_rl_ns=z.sum()*.0005)

def impact_report():
    name='step_0.9_-1.3_150_2.npz'
    traces={k:load_trace(p) for k,p in [('before',ROOT/'reference/direct.npz'),('intermediate',FIR/name),('predict',ROOT/'restrained'/name),('firm',BASE/'firm'/name)]}
    a=traces['before']
    for label,b in traces.items():
        check(int(b['start'])==152,'restart position')
        for k in ('request','reference','accepted'):
            check(np.array_equal(a[k],b[k]),'different '+k)
        check(np.array_equal(a['mit'][:,:,3:],b['mit'][:,:,3:]),'changed gains')
        check(not b['clips'].any(),'joint limit')
    out={k:load_stats(q)for k,q in traces.items()}
    for k in ('early_peak','early_20ms','early_ns','left_rear_peak','left_rear_20ms','all_peak','all_20ms'):
        check(out['firm'][k]<out['before'][k],k)
    return out

def distinct_report():
    from firm_grid import plan
    a=rows(BASE/'firm/distinct.csv')
    keys=[(*k[:5],k[-1]) for k in plan('distinct')]
    select(a,RAW_KEY,keys)
    out={}
    for sign in ('-1.3','1.3'):
        data=[r for r in a if r['r']==sign]
        good=[r for r in data if r['status']=='ok']
        failures=[dict(id=key(r,RAW_KEY),status=r['status'],axes=r['hits']) for r in data if r['status']!='ok']
        for r in good:check_raw(r,expected='Firm')
        out[sign]=dict(attempts=len(data),complete=len(good),failures=failures,valid_summary=raw_stats(good)if good else {})
    return out
