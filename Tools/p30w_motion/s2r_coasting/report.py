"""Score identical event schedules. Physical task completion and acceptance are deliberately separate."""
from collections import defaultdict
from statistics import mean
from pathlib import Path
import sys
from . import world,check,trial,held,batch
from .trial import HERE,OLD,read,require,save,sha,load,study
GROUPS={'减速核验':('开发','dev','taper'),'切换核验':('切换','dev','blend'),
        '减速复核':('减速回归','test','taper'),'切换复核':('切换回归','test','blend'),
        '留图核验':('留图','holdout','blend')}
KEYS={'avoid_'+k[0] for k in study.prior.base.scenarios('avoid')}

def gate(site,rows):
    if site not in world.SITES:return 'UNKNOWN'
    if any(r.get('site')!=site or r.get('strategy')!='long' or r.get('plan')!='holdout'
           or str(r.get('device'))!='0' or str(r.get('post_review_nonzero')) not in ('','0') for r in rows):return 'EVIDENCE'
    expected=KEYS if site in world.FULL else {trial.CLEAR}
    if len(rows)!=len(expected) or {r['kind'] for r in rows}!=expected:return 'INCOMPLETE'
    if len(rows)==1:return 'EMPTY_ONLY'
    bad={r['kind'] for r in rows if str(r['chosen'])!='1'}
    if trial.CLEAR in bad:return 'EMPTY'
    if bad-{'avoid_right','avoid_left'}:return 'LANE'
    return 'UNMARKED' if bad else 'OFFLINE_ONLY'

def compile(q,out):
    prior=[r for r in read(OLD/'汇总/积分.csv') if r['strategy']=='pulse' and r['plan']!='buffer' and r['kind']==trial.CLEAR]
    baseline={(r['site'],r['kind']):r for r in prior}
    rows=[];pairs=[];dispatch=[];groups=defaultdict(list)
    fields='site kind strategy plan provider phase signed steps reason chosen usable strict high_ms overlap_ms appearance_ms visible_frames observed_count range_ms vision_ms alarm_ms entry_ms deny_ms zero_ms stable_ms stopped_before while_blocked while_review post_review_nonzero modified first peak_rotation peak_shift_mm margin heading_deg home_mm fixed_m end_ms baseline trace source raw'.split()
    for group,(base,stage,method) in GROUPS.items():
        data=read(q/group/'任务.csv')
        episodes=defaultdict(list)
        for e in read(q/group/'回零.csv'):episodes[e['site'],e['kind'],e['strategy']].append(e)
        for r in data:
            site,kind,mode=r['site'],r['kind'],r['strategy']
            row={k:r[k] for k in fields}
            if mode=='base':baseline[site,kind]=row
            prev=baseline[site,kind]
            require(prev['trace']==row['baseline'] and prev['provider']==row['provider'],'pairing')
            ep=episodes[site,kind,mode]
            row.update(stage=stage,method=method,device=0,completed=int(row['reason']=='complete'),
                zero_count=len(ep),changed_stops=sum(int(x['transition'])>0 for x in ep),
                hip_peak=max(float(x['max_hip_jump']) for x in ep),raw_peak=max(float(x['raw_jump']) for x in ep))
            rows.append(row)
            groups[stage,mode,row['phase']].append(row)
            if mode=='base':continue
            passed,old=int(row['chosen']),int(prev['chosen'])
            pairs.append(dict(site=site,kind=kind,strategy=mode,stage=stage,phase=row['phase'],trace=row['trace'],
                old_trace=row['baseline'],prior_pass=old,current_pass=passed,delta=passed-old,old_reason=prev['reason'],
                reason=row['reason'],old_deg=prev['heading_deg'],new_deg=row['heading_deg'],old_mm=prev['home_mm'],
                new_mm=row['home_mm'],time_change_ms=int(row['end_ms'])-int(prev['end_ms']),same_endpoint=int(passed and old)))
    summary=[]
    for (stage,mode,phase),g in groups.items():
        def total(k):return sum(int(x[k] or 0) for x in g)
        def maximum(k):return max(abs(float(x[k])) for x in g)
        summary.append(dict(stage=stage,strategy=mode,phase=phase,runs=len(g),passed=total('chosen'),
            completed=total('completed'),signed=total('signed'),modified=total('modified'),changed_stops=total('changed_stops'),
            blocked=total('while_blocked'),review=total('while_review'),max_post_turn_deg=maximum('peak_rotation'),
            max_post_mm=maximum('peak_shift_mm'),peak_jump=maximum('hip_peak'),min_margin=min(float(x['margin']) for x in g),
            min_static_m=min(float(x['fixed_m']) for x in g),max_overlap_ms=maximum('overlap_ms'),
            worst_mm=maximum('home_mm'),worst_deg=maximum('heading_deg'),mean_end_s=mean(float(x['end_ms']) for x in g)/1e3))
    for s in world.SITES:
        g=[r for r in rows if r['site']==s and r['strategy']=='long']
        status=gate(s,g)
        require(status not in ['INCOMPLETE','EVIDENCE','UNKNOWN'],'missing')
        dispatch.append(dict(site=s,decision=status,tests=len(g),passed=sum(int(r['chosen']) for r in g),
            completed=sum(r['completed'] for r in g),sim_candidate=int(status=='OFFLINE_ONLY'),device=0))
    require(len(rows)==190 and len(pairs)==134 and len(baseline)>=56,'size')
    out.mkdir()
    for name,part in [('总表',rows),('配对',pairs),('分组',summary),('调度',dispatch)]:save(out,name,part)
if __name__=='__main__':compile(*map(Path,sys.argv[1:3]))
