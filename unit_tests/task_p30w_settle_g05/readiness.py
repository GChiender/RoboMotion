"""Verify the offline mid-rate evidence. This program cannot run or enable training."""
from itertools import product
from hashlib import sha256
import math,re,sys,json
import numpy as np
from measure import ROOT,tl,rows
from preflight import frozen,contract,BEFORE

BASE=ROOT/'verified'
MODES=('nominal','above','below','last_down','last_up','float32')
MUS=(.5,.7,.9)

def check(condition,context):
    if not condition:raise ValueError(context)

def finite(r,names):
    values=[float(r[k]) for k in names.split()]
    check(all(map(math.isfinite,values)),names)
    return values

def zeros(r,keys):
    check(not any(finite(r,keys)),keys)

def unique(items,keys,expected):
    keys=keys.split()
    wanted={tuple(map(str,k)) for k in expected}
    check(len(items)==len(wanted) and {tuple(r[k] for k in keys)for r in items}==wanted,'missing, duplicated or unknown '+str(keys))

def paired_baselines(data):
    expected=frozen()
    check(len(data)==len(expected),'wrong number of paired profiles')
    for r,(i,c,mu) in zip(data,expected,strict=True):
        check(all(r[k]==str(v) for k,v in dict(case=i,mu=mu,**c).items()),('plan mismatch',i))
        code=contract.source(c)
        check(sha256(code.tobytes()).hexdigest()==r['raw_sha'],'direction codes')
        check(all(re.fullmatch('[0-9a-f]{64}',r[k])for k in ('trace_sha','physical_sha')),'missing trace digest')
        check((len(code)+65)*40==int(r['physical_steps'])==int(r['steps'])*40,'truncated physics')
        check(finite(r,'width active phase_start phase_end slow_ticks stop_ok quiet500 zero_exact')==[271,18,0,17,18,1,1,1],'bad observation or terminal')
        zeros(r,'pre clips limits reset')
        a,b,e=finite(r,'area_deg final_deg error_deg')
        check(abs((b-a)-e)<1.e-10,'invalid angle')
        v,w=finite(r,'last_speed last_rate')
        check(v<.03 and w<.06 and max(finite(r,'peak_body peak_heading'))<=1.3,'failed velocity check')
        finite(r,'total discounted_return trajectory terminal')
    out={}
    for mu in MUS:
        a=[r for r in data if float(r['mu'])==mu]
        steps=sum(int(r['steps'])for r in a)
        check(steps==118640 and sum(int(r['active'])for r in a)==3600,'forward or active ticks')
        err=[abs(float(r['error_deg'])) for r in a]
        out[str(mu)]=dict(pairs=len(a),control_ticks=steps,mean_abs_deg=math.fsum(err)/len(err),max_abs_deg=max(err),outside_two=sum(e>2 for e in err))
    return out

def exposure(data,mult):
    check(mult in (1,2,3),'unknown probe scale')
    mus=MUS if mult==1 else (.7,)
    unique(data,'case mu mode window',product(range(200),mus,('wheel','diagonal','combined','wheel_hip','hip'),('first','last','all')))
    base={(r['case'],r['mu']):r for r in rows(BASE/'preflight/mid.csv')}
    crossings={m:set()for m in mus}
    for r in data:
        check(int(r.get('multiplier','1'))==mult,'mixed sensitivity')
        zeros(r,'plus_clips plus_limits plus_failed minus_clips minus_limits minus_failed')
        ref,goal,a,b,lo,hi=finite(r,'reference goal minus_final plus_final minus_shift plus_shift')
        d=base[r['case'],r['mu']]
        check(ref==float(d['final_deg']) and abs(goal-float(d['area_deg']))<1.e-10,'unpaired probe')
        check(abs(a-ref-lo)<1e-10 and abs(b-ref-hi)<1e-10,'wrong response delta')
        crossed=min(ref,a,b)<=goal<=max(ref,a,b)
        check(int(r['crossed'])==crossed,'invalid bracket')
        if crossed:crossings[float(r['mu'])].add(r['case'])
    return {str(m):len(v)for m,v in crossings.items()}

def streams():
    a=rows(BASE/'preflight/streams.csv')
    unique(a,'case mode',product(range(200),MODES))
    for r in a:
        raw=contract.source(contract.PLAN[int(r['case'])])
        check(r['code_sha']==sha256(raw.tobytes()).hexdigest() and int(r['ticks'])==len(raw),'invalid source')
        check(r['trace_sha']==sha256(contract.shape(raw).tobytes()).hexdigest(),'invalid filter')
    b=rows(BASE/'preflight/with_codes.csv')
    unique(b,'case mu encoding',product(range(200),MUS,MODES))
    for r in b:
        check(r['outcome']=='complete' and r['active']=='18' and r['same_float_commands']=='1','incomplete code replay')
        zeros(r,'stop limits clips max_leg_rad max_wheel_rad_s delta_deg')
    direct=rows(ROOT/'scan_mid.csv')
    unique(direct,'case mu encoding',product(range(200),MUS,MODES))
    test=[abs(float(r['delta_deg']))for r in direct if r['encoding']=='float32']
    return dict(canonical=len(b),codes=len(a),raw_fp32_max_deg=max(test),raw_fp32_over_001=sum(z>.01 for z in test))

def rooms():
    fixed=rows(BASE/'compat/fixed.csv')
    check(len(fixed)==14 and all(r['stop']=='1' and r['clips']==r['wheel']=='0' for r in fixed),'low rate')
    flat=rows(BASE/'compat/compatibility/flat.csv')
    check(len(flat)==72 and all(r['ok']=='True' and r['clips']=='0'for r in flat),'flat')
    arcs=[abs(float(r['radius_delta_percent']))for r in flat if r['fit_m']]
    check(len(arcs)==40 and all(map(math.isfinite,arcs)),'arcs')
    space=rows(BASE/'compat/rooms/rooms.csv')
    sites=set(r['site']for r in space)
    actions=set(r['action']for r in space)
    check(len(sites)==34 and len(actions)==10,'room plan')
    unique(space,'site action',product(sites,actions))
    for r in space:
        check(not r['contact'] and r['result']=='stopped' and r['zero_exact']=='1' and float(r['clearance_m'])>0,'contact or failed stop')
        zeros(r,'clipped_axis_steps rear_hip_steps pre wheel')
    return dict(previous=len(fixed),flat=len(flat),arc_count=len(arcs),median_radius_percent=float(np.median(arcs)),worst_radius_percent=max(arcs),
        rooms=len(sites),matched_actions=len(space),min_clearance_m=min(float(r['clearance_m'])for r in space))

def transitions():
    a=rows(BASE/'chains/chains.csv')
    unique(a,'event mu',product(('D02','D04','D05','D06','D07'),MUS))
    b=rows(BASE/'chains/stress.csv')
    check(len(b)==36,'sustained cases')
    for r in a+b:
        check(r['outcome']=='complete'and r['stop_ok']in ('','1'),'chain stop or refusal')
        zeros(r,'pre clips touch')
    n=0
    for label,count in [('full',3612),('extended',1704)]:
        g=rows(BASE/f'gaps/{label}.csv')
        check(len(g)==count,'gap count')
        for r in g:
            check(r['outcome']=='complete' and r['stopped']=='1','did not settle')
            zeros(r,'prior_clips clips wheel_limit pre')
        n+=len(g)
    adj=rows(BASE/'gaps/adjacent.csv')
    check(len(adj)==4792,'adjacent gaps')
    improvements={}
    for d in rows(BASE/'gaps/worst.csv'):
        section=[r for r in adj if r['shape']==d['shape'] and (d['selection']=='adjacent' or r['gap']=='74')]
        check(len(section)==int(d['pairs']),'paired observations')
        vals=[]
        for s in ('v037','candidate'):
            dif=[abs(float(r[s])-float(r[s+'_next']))for r in section]
            v=max(dif)
            check(math.isclose(v,float(d[s+'_max']),abs_tol=1e-10),'boundary max')
            vals.append(v)
        check(vals[1]<vals[0],'discontinuity shifted')
        improvements[d['shape']+'_'+d['selection']]=vals
    check(len(improvements)==6,'incomplete phase band')
    return dict(simulated_events=len(a),incomplete_reference=sorted(set(r['event']for r in a if r['source']=='incomplete')),
        sustained=len(b),raw_unbounded_over_13=sum(float(r['peak_control_wz'])>1.3 for r in b),
        adjacent_pairs=len(adj),scan_runs=n,max_delta_deg=improvements)

def inventory():
    path=BASE/'preflight'
    pairs=paired_baselines(rows(path/'mid.csv'))
    probes=rows(path/'sensitivity.csv')
    cross={1:exposure(rows(path/'coupled.csv'),1)}
    check(len(probes)==6000,'probe count')
    for a in (2,3):cross[a]=exposure([r for r in probes if r['multiplier']==str(a)],a)
    for d in rows(path/'directions.csv'):
        check(int(d['crossings'])==cross[int(d['multiplier'])][d['mu']],'crossing count')
    stats=json.loads((path/'fixtures.json').read_text())
    check(stats['only_fixtures']and not(stats['optimizer_created']or stats['checkpoint_loaded']or stats['updates']or stats['samples']),'training state')
    check(stats['bad_batches']==4 and stats['invalid_kl']==8,'negative fixtures')
    return dict(stage='offline_simulation_and_preflight_only',allow_training=False,
        holdout_read=False,hardware_io=False,deployable=False,ppo_samples=0,updates=0,
        independent_real=dict(accepted_sessions=0,required_sessions=2,minimum_sequences_each=5,calibrated_external_pose=False),
        missing=['independent_boot_calibration','locked_second_boot','calibrated_side_and_top_view','independent_contact_evidence','group_specific_release'],
        protocol_sha256=sha256((BEFORE/'design.json').read_bytes()).hexdigest(),
        opportunities_per_mu=3600,zero_overlay=pairs,paired_direction_crossings=cross,
        filtering=streams(),rooms=rooms(),transitions=transitions(),fixtures=stats)
if __name__=='__main__':
    result=inventory()
    if len(sys.argv)>1:tl.dump(ROOT/sys.argv[1],result)
    print(json.dumps(result,indent=2,ensure_ascii=False))
