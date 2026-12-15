from pathlib import Path
import sys, json
import numpy as np
from . import orders,clockfit,process
from .scene import HERE,ARMS,IDS,PREVIOUS,require,load,sha
from s2r_driveclock.metrics import output
from s2r_newaisle import distances
from s2r_newaisle.pin import DIGEST
from .score import csvrows

def compare(project):
    out=[]
    for s in IDS:
        for arm in ARMS:
            info=dict(site=s,arm=arm)
            a,b=[r/'试验'/arm/'ok'/s for r in (PREVIOUS,project)]
            x,y=[csvrows(r/'核验/单穿.csv')[0] for r in (a,b)]
            for name in ['wide_ms','near_ms','veto_ms','warning_ms','resume_ms','first_watch_ms','grant_ms','images_sha','messages_sha','rgb','pose']:
                info['old_'+name]=x[name];info['new_'+name]=y[name];info['same_'+name]=int(x[name]==y[name])
            out.append(info)
    return out

def save(project,source):
    root=project/'巡检'
    root.mkdir()
    require(sha(project/'新布局.json')==DIGEST,'map changed')
    output(root,'状态对照',compare(project))
    docs=[load(source/(s+'.json')) for s in IDS]
    tickets=[orders.gate(d) for d in docs]
    require([d['site'] for d in tickets]==list(IDS),'order')
    def flatten(k):return [r for d in docs for r in d[k]]
    trials,checks,visits,clocks,events=[flatten(k) for k in ('group','checks','visits','clocks','events')]
    stamps=clockfit.table()
    fit=clockfit.fit(stamps)
    for name,rows in [('工单',tickets),('执行',trials),('到站',visits),('横穿',checks),('配对时钟',stamps),
                      ('标定',fit),('相机',clocks),('时窗',events)]:output(root,name,rows)
    output(root,'配对',list(distances.compare(project)))
    measure=[]
    for distance in [1.4,1.2]:
        for arm in [*ARMS,'all']:
            rows=[r for r in checks if r['distance']==distance and arm in ('all',r['arm'])]
            def cutoff(k):return sum(r['inside%d_ms'%k]>=200 for r in rows)
            def minimum(k):return min((r[k] for r in rows if r[k] is not None),default=None)
            measure.append(dict(distance=distance,arm=arm,trials=len(rows),measured=sum(r['entry_raw_ms']!=None for r in rows),
                reached10=cutoff(10),reached50=cutoff(50),reached100=cutoff(100),
                mid=sum(r['cross_mid'] for r in rows),earlier=sum(r['stop_ok'] for r in rows),
                passed=sum(r['qualified_depth'] for r in rows),min_depth_mm=minimum('peak_depth_mm'),
                min_duration_ms=minimum('inside50_ms'),min_lead_ms=minimum('body_before_ms'),
                min_cmd_ms=minimum('cmd_before_ms'),gap_mm=minimum('gap_mm'),
                overlap_ms=sum(r['body_overlap_raw_ms'] or 0 for r in rows)))
    output(root,'对比',measure)
    timing=[]
    for wind in ('sim',*clockfit.WINDOWS,'all_real'):
        rows=[r for r in clocks if r['window']==wind or (wind=='all_real' and r['window']!='sim')]
        v=[r['shift_ms'] for r in rows if r['shift_ms']!=None]
        timing.append(dict(window=wind,trials=len(rows),rendered=sum(2*r['count'] for r in rows),
            no_hit=sum(r['sequence']==None for r in rows),unknown=sum(r['unknown'] for r in rows),
            matched=len(v),advance=sum(d<0 for d in v),same=sum(d==0 for d in v),late=sum(d>0 for d in v),
            min_ms=min(v) if v else None,median_ms=float(np.median(v)) if v else None,max_ms=max(v) if v else None))
    output(root,'时差',timing)
    chief=dict(simulated=True,device=False,network=False,physical_repeats=96,maps=32,new_maps=0,all_layouts=532,
        exposures=measure,clocks=timing,completed=sum(r['complete'] for r in trials),
        stations=len(visits),receipts=sum(r['approved'] for r in visits),home=sum(r['docked'] for r in trials),
        visit_mm=max(r['truth_receipt_mm'] for r in visits),visit_deg=max(abs(r['truth_receipt_deg']) for r in visits),
        home_mm=max(r['home_truth_mm'] for r in trials),physics_steps=sum(r['physics_steps'] for r in trials),
        images=sum(r['exact_frames'] for r in trials),new_pass=sum(t['approved'] for t in tickets),
        previous_formal_pass=sum(t['old_approved'] for t in tickets),previous_strict=sum(t['old_depth'] for t in tickets),
        both=sum(t['combined'] for t in tickets),review=[t['site'] for t in tickets if not t['combined']],
        old_phase_error=fit[4]['old_mae'],fitted_phase_error=fit[4]['d7_mae'],d7=fit[4]['d7_value'],d7_pair_lag=fit[9]['d7_value'])
    with (root/'摘要.json').open('x') as f: print(json.dumps(chief,ensure_ascii=False,indent=2,allow_nan=False),file=f)
    return chief
if __name__=='__main__':
    d=save(*map(Path,sys.argv[1:]))
    print({k:v for k,v in d.items() if not isinstance(v,list) or k=='review'})
