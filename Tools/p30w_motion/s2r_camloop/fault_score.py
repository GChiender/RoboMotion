"""Paired comparisons and compact recovery evidence for the six fixed routes."""
from pathlib import Path
import json,sys
import numpy as np
from s2r_newaisle.texture_run import require,write
from s2r_crossdepth.common_score import load,one
from .fault import ARMS,SITES
from .fault_audit import HERE,plans,baseline,audit,PIN
from .fault_phase import boundary,constant_control


def prefix(root,site,phase,row):
    """Check exactly equal inputs and plant outputs before the first policy difference."""
    folder=root/('early' if phase=='early' else '')/site
    left=folder/'original'/'单穿'
    right=folder/row['arm']/'单穿'
    stop=row['detected_ms'] or row['end_ms']
    def observed(path):
        return [x for x in load(path/'stream.json')['captured'] if x[1]<stop]
    old=observed(left)
    require(old==observed(right),'input prefix '+site)
    def distance(path):
        return [x for x in load(path/'range_input.json') if x[0]<stop]
    require(distance(left)==distance(right),'distance prefix '+site)
    with np.load(one(left,'trace.npz')) as a,np.load(one(right,'trace.npz')) as b:
        for name in ('plant','requested','command','observations','mit'):
            require(len(a[name])>=stop//20 and np.array_equal(a[name][:stop//20],b[name][:stop//20]),name+' prefix')
    return stop,len(old)


def cohort(site,src,root):
    ref,archive=baseline(src)
    rows=[];sources=[];pairs=[];sweep=None
    for phase in ('standard','early'):
        group={}
        for arm in ARMS:
            if arm=='healthy' and phase=='early':continue
            r,p=audit(root,src,arm,phase,ref)
            require(r['provider']==archive['provider'],'provider')
            rows.append(r);sources.append(p);group[arm]=r
        a,b,c=[group[k] for k in ('original','legacy','protected')]
        x,n=prefix(root,site,phase,b)
        y,m=prefix(root,site,phase,c)
        pairs.append(dict(site=site,phase=phase,provider=a['provider'],pre_status=a['pre_status'],
            legacy_equal_ms=x,legacy_payloads=n,protected_equal_ms=y,protected_payloads=m,
            original_reenabled_ms=a['stale_enable_ms'],original_motion_ms=a['stale_motion_ms'],
            original_overlap_ms=a['zone_motion_ms'],original_reason=a['reason'],
            legacy_reenabled_ms=b['stale_enable_ms'],legacy_motion_ms=b['stale_motion_ms'],
            legacy_lock_ms=b['detected_ms'],legacy_yaw_deg=b['stale_start_yaw_deg'],
            legacy_after_enable_ms=b['detected_ms']-b['stale_enable_ms']
                  if b['stale_enable_ms'] is not None and b['detected_ms'] is not None else None,
            legacy_reason=b['reason'],protected_lock_ms=c['detected_ms'],
            protected_reenabled_ms=c['stale_enable_ms'],protected_reason=c['reason'],
            protected_stationary_ms=c['final_still_ms'],protected_lead_ms=c['lead_ms'],
            protected_overlap_ms=c['zone_motion_ms'],protected_after_recovery_ms=c['after_recovery_ms']))
        if phase=='early':sweep=boundary(site,root,a['stale_enable_ms'],c['detected_ms'])
    return rows,sources,pairs,sweep


def tally(rows,sources,phases):
    require(len(rows)==42 and len({p['route'] for p in sources})==6,'different layouts')
    out=dict(device=False,independent_validation=False,distinct_existing_routes=len(SITES),new_layouts=0,
             sites=list(SITES),simulations=len(rows),steps=sum(r['steps'] for r in rows),archive_controls=len(SITES),
             historical_manifest=PIN)
    for group in ARMS:
        arms=[r for r in rows if r['arm']==group]
        out[group]=dict(trials=len(arms),complete=sum(r['final']=='COMPLETED' for r in arms),
            locked=sum(r['detected_ms'] is not None for r in arms),
            missed=sum(r['miss']==1 for r in arms),timeout=sum(r['reason']=='hold_timeout' for r in arms),
            stale_reenabled=sum(r['stale_enable_ms'] is not None for r in arms),
            new_requests=sum(r['stale_request_ms'] is not None for r in arms),
            motion_from_still=sum(r['stale_motion_ms'] is not None for r in arms),
            active_in_zone=sum((r['zone_motion_ms'] or 0)>0 for r in arms))
    healthy=[r for r in rows if r['arm']=='healthy']
    out['healthy']['identical_archived']=sum(r['healthy_changed']==0 for r in healthy)
    guarded=[r for r in rows if r['arm']=='protected']
    out['protected'].update(min_recovery_ms=min(r['after_recovery_ms'] for r in guarded),
        max_recovery_ms=max(r['after_recovery_ms'] for r in guarded),
        min_lead_ms=min(r['lead_ms'] for r in guarded),
        min_gap_mm=min(r['gap_mm'] for r in guarded),
        max_detection_ms=max(r['detect_delay_ms'] for r in guarded),
        min_detection_ms=min(r['detect_delay_ms'] for r in guarded),
        locked_release=sum(r['post_lock_release_ms'] is not None for r in guarded))
    out['fixed_trace']=dict(positions=sum(p['positions'] for p in phases),
        too_late=sum(p['too_late'] for p in phases),min_lead_ms=max(p['all_from_ms'] for p in phases),
        constant_digest_false_lock_ms=constant_control())
    return out


def run(folder,root):
    spec=plans()
    rows=[];sources=[];pairs=[];phases=[]
    for site in SITES:
        a,b,c,d=cohort(site,spec[site],root)
        rows.extend(a);sources.extend(b);pairs.extend(c);phases.append(d)
    stats=tally(rows,sources,phases)
    folder.mkdir(parents=True)
    for tag,data in (('闭环',rows),('配对',pairs),('来源',sources),('移相',phases)):
        write(folder/(tag+'.csv'),data)
    (folder/'汇总.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    from .fault_report import report
    (folder/'报告.md').write_text(report(stats,rows,pairs))

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'试验')
